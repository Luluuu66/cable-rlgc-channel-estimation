"""Generate test predictions, then score. Also supports channel-only inference."""
from pathlib import Path
import argparse
import time
import numpy as np
import joblib
from threadpoolctl import threadpool_limits
import design as d
from blend import Hybrid,mix,moments,ratio

def load(out,r):
    # Only restore trusted, locally trained joblib bundles with locked hashes.
    path=out/f"model{r+1}.joblib"
    assert d.sha(path)==d.read(out/"locked.json")["files"][path.name]
    return Hybrid(joblib.load(path))

def error(z,y):
    return np.mean(abs(y-z)**2,axis=1)

def batch(out,models,ll,q,i,snr):
    shape=(len(d.LOAD),d.REPS,d.B,2)
    losses=np.empty((*shape,len(d.METHODS)))
    weights=np.empty((*shape,4))
    scalar=np.empty(shape)
    strict=np.empty_like(weights)
    hashes=np.empty((len(d.LOAD),d.REPS,4),"S64")
    obs=np.empty((len(d.LOAD),),"S64")
    maxima=np.zeros((len(d.LOAD),d.REPS))
    power,iq,n=0.,0.,0
    extra={}
    for j in range(len(d.LOAD)):
        h,clean,scale=d.measurement(ll,q,i,j,snr)
        obs[j]=d.digest(h)
        w=(h-clean)/(scale*10**(-snr/20))[:,None]
        power+=np.sum(abs(w)**2)*.5
        iq+=np.sum(w.real*w.imag)
        n+=w.size
        del clean,scale,w
        # All deployable predictions are completed before scoring.
        outputs=[model.compare(h) for model in models]
        assert d.digest(h)==obs[j].decode()
        z=d.labels(ll,q,i,j)
        if (i,j,snr)==(3,0,20):
            extra["anchor"]=np.asarray([[p[k] for k in d.METHODS[:4]] for p,*_ in outputs],
                                       dtype=np.complex64)
        for r,(pred,w,u,v) in enumerate(outputs):
            weights[j,r]=w.reshape(d.B,2,4)
            scalar[j,r]=u.reshape(d.B,2)
            strict[j,r]=v.reshape(d.B,2,4)
            a,b=pred["P"],pred["H2"]
            pred["Perm"]=mix(a,b,np.roll(w,2,axis=0))
            pred["Oracle"]=mix(a,b,ratio(*moments(z,a,b)))
            assert tuple(pred)==d.METHODS
            for k,(key,value) in enumerate(pred.items()):
                losses[j,r,:,:,k]=error(z,value).reshape(d.B,2)
                if k<4:
                    hashes[j,r,k]=d.digest(value)
            maxima[j,r]=np.max(abs(pred["M"]-z))
            # Oracle must dominate every member of the same convex family.
            assert np.all(losses[j,r,:,:,10,None] <=
                          losses[j,r][:,:,[1,2,3,4,5,6,7,9]]+1e-9)
        del outputs,z,h,pred,a,b
    for u in (weights,strict,scalar):
        assert np.isfinite(u).all() and u.min()>=0 and u.max()<=1
    assert np.isfinite(losses).all() and losses.min()>=0
    assert abs(power/n-1)<6/np.sqrt(n) and abs(iq/n)<6/np.sqrt(n)
    name=out/f"band{i}_snr{snr:02}.npz"
    tmp=name.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez(f,mse=losses,w=weights,scalar=scalar,strict=strict,pred_sha=hashes,
                 H_sha=obs,noise_power=power/n,iq=iq/n,max_abs=maxima,**extra)
    tmp.replace(name)

def run(out):
    _,ll,q=d.frozen(out)
    start=time.perf_counter()
    key=d.sha(out/"locked.json")
    mark=out/"started.json"
    if not mark.exists():
        d.dump(mark,dict(lock=key))
    assert d.read(mark)["lock"]==key
    models=[load(out,r) for r in range(d.REPS)]
    files={}
    for i in range(len(d.LENS)):
        for snr in d.SNRS:
            name=f"band{i}_snr{snr:02}.npz"
            if not (out/name).exists():
                batch(out,models,ll,q,i,snr)
            files[name]=d.sha(out/name)
            print(f"{len(files)}/35 {name} {time.perf_counter()-start:.1f}s",flush=True)
    assert d.sha(out/"locked.json")==key
    if not (out/"complete.json").exists():
        d.dump(out/"complete.json",files)
    assert files==d.read(out/"complete.json")
    print("All inference files sealed.",flush=True)

def export(out,dest,r,source,i,j,snr):
    _,ll,q=d.frozen(out)
    model=load(out,r)
    if source is not None:
        with np.load(source,allow_pickle=False) as f:
            h=f["H"]
        m,w=model.predict(h)
        payload=dict(M=m,w=w,freq_hz=d.sim.FREQ[d.sim.BINS],fit=r+1)
    else:
        h=d.measurement(ll,q,i,j,snr)[0]
        pred,w,_,_=model.compare(h)
        z=d.labels(ll,q,i,j)
        name=f"band{i}_snr{snr:02}.npz"
        assert d.sha(out/name)==d.read(out/"complete.json")[name]
        with np.load(out/name) as f:
            assert d.digest(h)==f["H_sha"][j].decode()
            np.testing.assert_array_equal(f["w"][j,r].reshape(-1,4),w)
            for k,key in enumerate(d.METHODS[:4]):
                assert d.digest(pred[key])==f["pred_sha"][j,r,k].decode()
                np.testing.assert_allclose(error(z,pred[key]),f["mse"][j,r,:,:,k].ravel(),
                                           atol=1e-10,rtol=0)
        length,rs=d.sim.test_design(ll,q,i,j)
        payload=dict(H=h,Z=z,w=w,length_m=length,resistance_ohm=rs,snr=snr,load=d.LOAD[j],
                     freq_hz=d.sim.FREQ[d.sim.BINS],fit=r+1,**pred)
    with dest.open("xb") as fp:
        np.savez(fp,**payload)
    print("Saved",dest)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=d.OUT)
    p.add_argument("--input",type=Path,help="NPZ containing only a complex matrix H, 928 columns")
    p.add_argument("--export",type=Path,help="Nonexistent NPZ destination for inference or replay")
    p.add_argument("--fit",type=int,choices=range(1,6),default=1)
    p.add_argument("--lower",type=int,choices=[x[0] for x in d.LENS],default=900)
    p.add_argument("--load",choices=d.LOAD,default="R")
    p.add_argument("--snr",type=int,choices=d.SNRS,default=20)
    args=p.parse_args()
    if args.input and not args.export:
        p.error("--input needs --export")
    with threadpool_limits(limits=1):
        if args.export:
            export(args.out,args.export,args.fit-1,args.input,[a for a,b in d.LENS].index(args.lower),
                   d.LOAD.index(args.load),args.snr)
        else:
            run(args.out)
