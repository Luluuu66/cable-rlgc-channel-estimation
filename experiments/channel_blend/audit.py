"""Independent checks of equations, tree traversal, aggregate errors, and bootstraps."""
import csv
from pathlib import Path
import sys
import joblib
import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

import design as d
from blend import Hybrid
from verify import reference,ref_truth,ref_features

# Post-scoring numerical audit. Preserve the original scores and counts.
# Reordering floating point reductions changes the sign of some exact ties.
TOL=1e-12

def check_count(c,key,delta,changes):
    raw=int(c[key])
    clear=int((delta>TOL).sum())
    possible=int((delta>=-TOL).sum())
    assert clear<=raw<=possible,(c["length"],c["load"],c["snr"],key,raw,clear,possible)
    if clear!=raw:
        changes.append(dict(length=c["length"],load=c["load"],snr=c["snr"],
                            field=key,unadjusted=raw,checked=clear))
        c[key]=str(clear)

def records(out,name):
    with (out/(name+".csv")).open(encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))

def independent_features(h,train):
    z=ref_features(train,h)
    distances=cdist(z[len(train):],z[:len(train)],"sqeuclidean")
    def power(a):
        return 20*np.log10(np.linalg.norm(a)/np.sqrt(len(a)))
    def corr(a,k):
        return np.vdot(a[:-k],a[k:])/(np.linalg.norm(a[:-k])*np.linalg.norm(a[k:]))
    rows=[]
    for x,row in zip(h,distances):
        parts=np.split(x,4)
        powers=[power(a) for a in parts]
        low=[power(a) for a in np.split(parts[0],4)]
        t=corr(x,1)
        a=np.array([corr(b,1) for b in parts])
        b=np.array([corr(b,4) for b in parts])
        rows.append([power(x),*powers,*np.diff(powers),*low,*np.diff(low),np.angle(t),abs(t),
                     *np.angle(a),*np.angle(a/t),*abs(a),*abs(b),row.min()])
    return np.asarray(rows)

def manual_weights(features,forest):
    def leaf(row,t):
        node=0
        while t.children_left[node]>=0:
            branch=row[t.feature[node]]<=t.threshold[node]
            node=(t.children_left if branch else t.children_right)[node]
        return t.value[node,0,0]
    return np.clip(np.asarray([[np.mean([leaf(row,est.tree_) for est in g.estimators_])
                                for g in forest] for row in features.astype(np.float32)]),0.,1.)

def audit(out):
    (dev,ll,q)=d.frozen(out)
    files=d.read(out/"complete.json")
    tab=records(out,"cells")
    cells={(c["length"],c["load"],int(c["snr"])):c for c in tab}
    fits={(a["group"],int(a["fit"])):a for a in records(out,"fits")}
    summary={r["group"]:r for r in records(out,"summary")}
    assert len(files)==35 and len(cells)==len(tab)==175 and len(fits)==1005 and len(summary)==26
    cases={}
    changes=[]
    spectral=0
    noise=[]
    for band in range(5):
        for snr in d.SNRS:
            name=f"band{band}_snr{snr:02}.npz"
            assert d.sha(out/name)==files[name]
            with np.load(out/name) as f:
                mse=f["mse"]
                assert mse.shape==(5,5,180,2,11) and np.isfinite(mse).all()
                assert np.isfinite(f["max_abs"]).all()
                noise.append(float(f["noise_power"]))
                assert (f["H_sha"]!=b"").all() and (f["pred_sha"]!=b"").all()
                for k in ("w","strict","scalar"):
                    assert f[k].min()>=0 and f[k].max()<=1
                for j in range(5):
                    key=d.NAMES[band],d.LOAD[j],snr
                    c=cells[key]
                    tag="_".join(map(str,key))
                    assert int(c["outside"])==int(band in [0,3,4])
                    scores=np.sqrt(mse[j].mean((1,2)))
                    observed=np.sqrt(mse[j].mean((0,1,2)))
                    np.testing.assert_allclose([float(c[m]) for m in d.METHODS],observed,atol=1e-11,rtol=0)
                    np.testing.assert_allclose([float(c[f"w{k}"]) for k in range(1,5)],
                        f["w"][j].mean((0,1,2)),atol=1e-11,rtol=0)
                    for r in range(5):
                        np.testing.assert_allclose([float(fits[tag,r+1][m]) for m in d.METHODS],
                                                   scores[r],atol=1e-11,rtol=0)
                    assert int(c["win"])==int(observed[3]<min(observed[:3]))
                    assert abs(min(observed[:3])-observed[3])>TOL
                    check_count(c,"fit_wins",scores[:,:3].min(1)-scores[:,3],changes)
                    blocks=np.sqrt(mse[j].mean((0,2)))
                    check_count(c,"group_wins",blocks[:,:3].min(1)-blocks[:,3],changes)
                    for ref in d.REFS:
                        k=d.METHODS.index(ref)
                        check_count(c,"nfit_"+ref,scores[:,k]-scores[:,3],changes)
                    for k in [1,2,3,4,5,6,7,9]:
                        assert (mse[j,...,10]<=mse[j,...,k]+1e-9).all()
                    cases[key]=mse[j].mean(2)
                if (band,snr)==(3,20):
                    lengths,res=d.sim.test_design(ll,q,3,0)
                    z=ref_truth(lengths,res,"R")
                    actual=np.sqrt((abs(f["anchor"].astype(complex)-z)**2).mean(axis=3))
                    stored=np.sqrt(mse[0,:,:,:,:4].reshape(5,-1,4).transpose(0,2,1))
                    np.testing.assert_allclose(actual,stored,rtol=0,atol=3e-6)
                    spectral=actual.size
    outer=[]
    for key,loss in cases.items():
        if key[0] not in ("500-800","800-900"):
            outer.append(loss)
    assert len(outer)==105
    pooled=np.mean(outer,axis=0)
    for group,row in summary.items():
        scores=np.array([[float(fits[group,t][m]) for m in d.METHODS] for t in range(1,6)])
        expected=np.sqrt(np.mean(scores**2,axis=0))
        np.testing.assert_allclose(expected,[float(row[k]) for k in d.METHODS],atol=1e-11,rtol=0)
        assert int(row["fit_wins"])==int((scores[:,3]<scores[:,:3].min(1)).sum())
    row=summary["outside"]
    np.testing.assert_allclose(np.sqrt(pooled.mean((0,1))),[float(row[m]) for m in d.METHODS],
                               atol=1e-11,rtol=0)
    # Index the paired loss cube directly, independent of the two count matrices.
    g=d.rng(15)
    train=g.integers(5,size=(10000,5))
    test=g.integers(180,size=(10000,180))
    draws=np.empty((10000,5))
    for start in range(0,len(train),100):
        ii=slice(start,start+100)
        draws[ii]=np.sqrt(pooled[train[ii,:,None],test[ii,None,:],:5].mean((1,2)))
    hold=np.sqrt(pooled.mean(0)[test,:5].mean(1))
    for key in d.REFS:
        k=d.METHODS.index(key)
        for arr,prefix in ((draws,"adj"),(hold,"fixed")):
            ci=np.percentile(arr[:,k]-arr[:,3],[.625,99.375])
            expected=[float(row[prefix+t+"_"+key]) for t in ("lo","hi")]
            np.testing.assert_allclose(ci,expected,atol=1e-10,rtol=0)
    worst=0.
    count=0
    for r in range(5):
        i,j,snr=(r+3)%5,r,d.SNRS[[0,1,3,4,6][r]]
        bundle=joblib.load(out/f"model{r+1}.joblib")
        h0,z0=d.base_data(dev[r],r)
        np.testing.assert_array_equal(h0,bundle["h"])
        np.testing.assert_array_equal(z0,bundle["z"])
        h=d.measurement(ll,q,i,j,snr)[0]
        ids=np.array([0,1,17,104,201,358,359])
        query=h[ids]
        ll1,rr1=d.sim.test_design(ll,q,i,j)
        z=ref_truth(ll1[ids],rr1[ids],d.LOAD[j])
        e,p,b=reference(h0,z0,query,[d.FIXED]*2)
        x=independent_features(query,h0)
        w=manual_weights(x,bundle["main"])
        a=np.repeat(w,d.SIZE,axis=1)
        m=p*a+b*(1-a)
        with np.load(out/f"band{i}_snr{snr:02}.npz") as f:
            assert d.digest(h)==f["H_sha"][j].decode()
            np.testing.assert_allclose(f["w"][j,r].reshape(-1,4)[ids],w,atol=1e-10,rtol=0)
            actual=np.sqrt(np.mean(abs(np.stack([e,p,b,m])-z)**2,axis=2)).T
            expected=np.sqrt(f["mse"][j,r].reshape(-1,len(d.METHODS))[ids,:4])
            worst=max(worst,float(abs(actual-expected).max()))
            assert worst<1e-6
            count+=actual.size
        deploy=Hybrid(bundle)
        y,wi=deploy.predict(query)
        np.testing.assert_allclose(y,m,rtol=0,atol=1e-6)
        np.testing.assert_allclose(wi,w,rtol=0,atol=1e-10)
        yh,wh=deploy.predict(query[:1])
        np.testing.assert_allclose(yh,y[:1],rtol=0,atol=1e-6)
        np.testing.assert_allclose(wh,w[:1],rtol=0,atol=1e-10)
        del deploy,bundle
    d.write_csv(out/"cells_checked.csv",tab)
    if changes:
        d.write_csv(out/"numerical_ties.csv",changes)
    names=["cells.csv","summary.csv","fits.csv","complete.json","locked.json","started.json",
           "cells_checked.csv"]+(["numerical_ties.csv"] if changes else [])
    result=dict(cells=len(cells),fits=len(fits),checks=count,anchor_curves=spectral,
        paired_intervals=8,max_abs_rmse_difference=worst,noise_range=[min(noise),max(noise)],
        numerical_tolerance=TOL,counts_adjusted=len(changes),
        saved={n:d.sha(out/n) for n in names})
    target=out/"verified.json"
    if target.exists():
        assert d.read(target)==result
    else:
        d.dump(target,result)
    print(result)

if __name__=="__main__":
    with threadpool_limits(limits=1):
        audit(Path(sys.argv[1]) if len(sys.argv)>1 else d.OUT)
