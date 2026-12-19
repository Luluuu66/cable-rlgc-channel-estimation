"""Gates are learned on labelled development data. Prediction accepts H only."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

import design as d
from models import Regression, FIXED, kernel, distance, restore, cmplx

TREES, LEAF = 64, 4
EPS = 1e-24

def h2_fit(h,z):
    q = h*h
    center = q.mean(0)
    q -= center
    b = z.mean(0)
    denom = np.sum(abs(q)**2,axis=0)
    assert np.min(denom)>0
    slope = np.sum(q.conj()*(z-b),axis=0)/denom
    return b-center*slope, slope

def h2_apply(line,h):
    return line[0]+line[1]*(h*h)

def matrix(h):
    h=np.asarray(h,dtype=np.complex128,order="C")
    if h.ndim!=2 or h.shape[1]!=d.sim.NF or not len(h) or not np.isfinite(h).all():
        raise ValueError("Expected finite complex H of shape (n, 928)")
    return h

def channel_features(h,nearest):
    """No labels, predictions, cable metadata, or statistics of other query rows."""
    n=len(h)
    v=h.reshape(n,4,d.SIZE)
    bands=np.mean(abs(v)**2,axis=2)
    fine=np.mean(abs(h[:,:d.SIZE].reshape(n,4,-1))**2,axis=2)
    power=np.mean(abs(h)**2,axis=1)
    def coherence(x,lag):
        y,z=x[...,lag:],x[...,:-lag]
        denom=np.sqrt(np.mean(abs(y)**2,axis=-1)*np.mean(abs(z)**2,axis=-1))
        return np.mean(y*z.conj(),axis=-1)/np.maximum(denom,EPS)
    c1=coherence(v,1)
    c4=coherence(v,4)
    all_c=coherence(h,1)
    def db(x):
        return 10*np.log10(np.maximum(x,EPS))
    # Power, spectral tilt, fine structure at the low end, relative phase
    # increments, coherence and distance to the base training channels.
    result=np.column_stack([db(power),db(bands),np.diff(db(bands),axis=1),
                            db(fine),np.diff(db(fine),axis=1),
                            np.angle(all_c),abs(all_c),np.angle(c1),
                            np.angle(c1*all_c[:,None].conj()),abs(c1),abs(c4),nearest])
    assert result.shape==(n,34) and np.isfinite(result).all()
    return result

class Experts:
    def __init__(self,h,z):
        self.base=Regression(h,z)
        self.h2=h2_fit(h,z)
        self.linear=[self.base.coefficients(k,*FIXED) for k in (0,2)]

    def evaluate(self,h):
        h=matrix(h)
        x=self.base.transform(h)
        dist=distance(x,self.base.x)
        phi=channel_features(h,dist.min(axis=1))
        k=kernel(dist,FIXED[0])
        vals=[restore(h,cmplx(k@alpha+offset),self.base.base,j*2)
              for j,(alpha,offset) in enumerate(self.linear)]
        return (*vals,h2_apply(self.h2,h),phi)

def moments(z,p,b):
    """MSE(b+w(p-b)) = MSE(b) - 2*w*num + w**2*den within each band."""
    delta=(p-b).reshape(-1,4,d.SIZE)
    target=(z-b).reshape(delta.shape)
    den=np.mean(abs(delta)**2,axis=2)
    num=np.mean((delta.conj()*target).real,axis=2)
    return num,den

def ratio(num,den,clip=True):
    w=np.divide(num,den,out=np.zeros_like(num,dtype=float),where=den>0)
    return np.clip(w,0.,1.) if clip else w

def train_gates(x,num,den,rep,role):
    outputs=[]
    for k,(n,q) in enumerate(zip(num.T,den.T)):
        if q.sum()<=0:
            raise ValueError("Identical experts on all training rows")
        # Use raw projections. Clipping the responses before regression would
        # shift the squared-error optimum in each tree leaf.
        y=ratio(n,q,False)
        forest=ExtraTreesRegressor(n_estimators=TREES,min_samples_leaf=LEAF,
            random_state=int(d.rng(14,rep,role,k).integers(1,2**31)),n_jobs=1)
        forest.fit(x,y,sample_weight=q/q.mean())
        outputs.append(forest)
    return outputs

def weights(group,x):
    return np.clip(np.column_stack([tree.predict(x) for tree in group]),0.,1.)

def mix(p,b,w):
    w=np.asarray(w)
    if w.ndim!=2 or w.shape[0] not in (1,len(p)) or w.shape[1] not in (1,4):
        raise ValueError("Invalid gate dimensions")
    if not np.all((w>=0)&(w<=1)):
        raise ValueError("Weight outside convex range")
    return b+((p-b).reshape(len(p),4,d.SIZE)*w[:,:,None]).reshape(p.shape)

def strict_oof(h,z):
    """Each training length is out of sample in both of its load rows."""
    folds=(np.arange(len(h))//2)%5
    x=np.zeros((len(h),34))
    n,q=np.zeros((2,len(h),4))
    for k in range(5):
        hold=folds==k
        e=Experts(h[~hold],z[~hold])
        _,p,b,x[hold]=e.evaluate(h[hold])
        n[hold],q[hold]=moments(z[hold],p,b)
    return x,n,q

def build(dev,rep):
    h,z=d.base_data(dev,rep)
    model=Experts(h,z)
    x0,n0,d0=strict_oof(h,z)
    strict=train_gates(x0,n0,d0,rep,0)
    ch,cz=d.calibration(dev,rep)
    res=[model.evaluate(ch[k:k+350]) for k in range(0,len(ch),350)]
    _,p,b,x=[np.vstack([r[j] for r in res]) for j in range(4)]
    n,q=moments(cz,p,b)
    result=dict(h=h,z=z,strict=strict,
        main=train_gates(x,n,q,rep,1),
        scalar=train_gates(x,n.sum(1,keepdims=True),q.sum(1,keepdims=True),rep,2),
        fixed=ratio(n.sum(0,keepdims=True),q.sum(0,keepdims=True)),
        hplus=h2_fit(np.vstack([h,ch]),np.vstack([z,cz])))
    return result

class Hybrid:
    """Public inference interface. Neither SNR nor length nor load is an input."""
    def __init__(self,bundle):
        self.experts=Experts(bundle["h"],bundle["z"])
        self.bundle=bundle

    def predict(self,h):
        _,p,b,x=self.experts.evaluate(h)
        w=weights(self.bundle["main"],x)
        return mix(p,b,w),w

    def compare(self,h):
        h=matrix(h)
        e,p,b,x=self.experts.evaluate(h)
        main=weights(self.bundle["main"],x)
        scalar=weights(self.bundle["scalar"],x)
        strict=weights(self.bundle["strict"],x)
        pred=dict(E=e,P=p,H2=b,M=mix(p,b,main),F=mix(p,b,self.bundle["fixed"]),
                  Half=(p+b)/2,Scalar=mix(p,b,scalar),Strict=mix(p,b,strict),
                  Hplus=h2_apply(self.bundle["hplus"],h))
        assert all(np.isfinite(a).all() for a in pred.values())
        return pred,main,scalar,strict
