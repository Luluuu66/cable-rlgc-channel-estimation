"""Portable channel-only predictor. Requires only NumPy and a fitted NPZ bundle."""
import argparse
from pathlib import Path
import numpy as np

def _forest(p,features):
    # scikit-learn compares float32 features to float64 thresholds.
    x=features.astype(np.float32)
    rows=np.arange(len(x))[:,None]
    nodes=np.broadcast_to(p["roots"],(len(x),len(p["roots"]))).copy()
    for _ in range(int(p["depth"])+1):
        col=p["feature"][nodes]
        if np.all(col<0):
            break
        # Leaves point to themselves and no longer move.
        left=x[rows,np.maximum(col,0)]<=p["threshold"][nodes]
        nodes=np.where(left,p["left"][nodes],p["right"][nodes])
    if not np.all(p["feature"][nodes]<0):
        raise ValueError("Invalid forest depth")
    return np.clip(p["value"][nodes].reshape(len(x),4,-1).mean(2),0.,1.)

def _measure(h,distance):
    band=h.reshape(-1,4,232)
    low=h[:,:232].reshape(-1,4,58)
    def db(v):
        return 10*np.log10(np.maximum(np.mean(abs(v)**2,axis=-1),1e-24))
    def corr(v,k):
        a,b=v[...,k:],v[...,:-k]
        scale=np.sqrt(np.mean(abs(a)**2,axis=-1)*np.mean(abs(b)**2,axis=-1))
        return np.mean(a*np.conj(b),axis=-1)/np.maximum(scale,1e-24)
    c=corr(h,1)
    u=corr(band,1)
    return np.column_stack([db(h),db(band),np.diff(db(band),axis=1),
                            db(low),np.diff(db(low),axis=1),np.angle(c),abs(c),
                            np.angle(u),np.angle(u*np.conj(c[:,None])),abs(u),
                            abs(corr(band,4)),distance.min(1)])

def _predict(p,h):
    db=(20*np.log10(np.maximum(abs(h),1e-12))).reshape(-1,4,232)
    raw=np.column_stack([h.real,h.imag])
    stats=np.column_stack([db.mean(2),db.std(2)])
    x=np.column_stack([(raw-p["raw_mu"])/p["raw_sd"]/np.sqrt(1856),
                       (stats-p["stats_mu"])/p["stats_sd"]/np.sqrt(8)])/np.sqrt(2)
    train=p["training_features"]
    dist=-2*(x@train.T)
    dist+=np.einsum("ij,ij->i",train,train)
    dist+=np.einsum("ij,ij->i",x,x)[:,None]
    dist=np.maximum(dist,0.)
    w=_forest(p,_measure(h,dist))
    k=np.exp(-dist/(2*float(p["width"])**2))
    output=np.ascontiguousarray(k@p["alpha"]+p["intercept"]).view(np.complex128)
    phase=p["base"]+output*np.exp(2j*np.angle(h))
    squared=p["a"]+p["c"]*(h*h)
    z=squared+np.repeat(w,232,axis=1)*(phase-squared)
    if not np.isfinite(z).all() or not np.isfinite(w).all():
        raise ValueError("Non-finite prediction")
    return z,w

class Predictor:
    """Call predict(H) with complex channel rows, 1 MHz + k*31.25 kHz, k=0..927."""
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as f:
            self.params={k:f[k] for k in f.files}
        self.freq_hz=self.params["freq_hz"]
        if not np.array_equal(self.freq_hz,1_000_000+31_250*np.arange(928)):
            raise ValueError("Wrong model frequency grid")

    def predict(self,H):
        h=np.asarray(H)
        if h.ndim==1:
            h=h[None,:]
        if h.ndim!=2 or h.shape[1]!=928 or not len(h) or not np.iscomplexobj(h):
            raise ValueError("Expected H, a complex channel matrix with 928 columns")
        if not np.isfinite(h).all():
            raise ValueError("H contains missing or infinite values")
        out=np.empty(h.shape,dtype=complex)
        weights=np.empty((len(h),4))
        for start in range(0,len(h),360):
            index=slice(start,start+360)
            out[index],weights[index]=_predict(self.params,np.ascontiguousarray(h[index],dtype=complex))
        return out,weights

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("input",type=Path,help="NPZ containing H and optionally freq_hz")
    parser.add_argument("output",type=Path,help="A new NPZ file")
    args=parser.parse_args()
    model=Predictor(args.model)
    with np.load(args.input,allow_pickle=False) as data:
        if "freq_hz" in data and not np.array_equal(data["freq_hz"].reshape(-1),model.freq_hz):
            parser.error("Input frequencies must match the trained frequency grid in Hz")
        z,w=model.predict(data["H"])
    with args.output.open("xb") as fp:
        np.savez(fp,M=z,w=w,freq_hz=model.freq_hz)
    print("Predicted",len(z),"channel rows in",args.output)
