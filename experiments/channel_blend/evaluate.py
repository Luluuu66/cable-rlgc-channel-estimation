"""Aggregate sealed predictions. A block spans all three factors and the paired loads."""
from pathlib import Path
import sys
import numpy as np
from threadpoolctl import threadpool_limits
import design as d

OUTSIDE=(0,3,4)

def groups(keys):
    yield "outside",[i for i,(l,j,s) in enumerate(keys) if l in OUTSIDE]
    yield "inside",[i for i,(l,j,s) in enumerate(keys) if l not in OUTSIDE]
    yield "all",list(range(len(keys)))
    yield "anchor",[keys.index((3,0,20))]
    for l in range(5):
        yield "length_"+d.NAMES[l],[i for i,(k,j,s) in enumerate(keys) if k==l]
        yield "R_"+d.NAMES[l],[i for i,(k,j,s) in enumerate(keys) if k==l and j==0]
    for j in range(5):
        yield "load_"+d.LOAD[j],[i for i,(k,a,s) in enumerate(keys) if k in OUTSIDE and j==a]
    for snr in d.SNRS:
        yield f"snr_{snr}",[i for i,(k,j,s) in enumerate(keys) if k in OUTSIDE and s==snr]

def raw(out):
    d.frozen(out)
    assert d.read(out/"started.json")==dict(lock=d.sha(out/"locked.json"))
    files=d.read(out/"complete.json")
    assert len(files)==35
    keys,loss,weights,tail=[],[],[],[]
    for i in range(5):
        for snr in d.SNRS:
            name=f"band{i}_snr{snr:02}.npz"
            assert files[name]==d.sha(out/name)
            with np.load(out/name) as f:
                a,w=f["mse"],f["w"]
                assert a.shape==(5,5,d.B,2,len(d.METHODS)) and np.isfinite(a).all()
                assert np.min(a)>=0 and np.isfinite(w).all() and np.min(w)>=0 and np.max(w)<=1
                for j in range(5):
                    keys.append((i,j,snr))
                    loss.append(a[j].mean(2))
                    weights.append(w[j])
                    tail.append(f["max_abs"][j].max())
    return keys,np.asarray(loss),np.asarray(weights),np.asarray(tail)

def counts():
    g=d.rng(15)
    fits=g.integers(d.REPS,size=(10000,d.REPS))
    tests=g.integers(d.B,size=(10000,d.B))
    train=np.stack([np.bincount(row,minlength=d.REPS) for row in fits])/d.REPS
    test=np.stack([np.bincount(row,minlength=d.B) for row in tests])/d.B
    return (train[:,:,None]*test[:,None,:]).reshape(len(train),-1),test

def statistics(row,loss,w,peak,boot,conditional):
    point=np.sqrt(loss.mean((0,1)))
    scores=np.sqrt(loss.mean(axis=1))
    paired=loss.mean(axis=0)
    repwin=scores[:,3]<scores[:,:3].min(axis=1)
    win=point[3]<point[:3].min()
    row.update(best=d.METHODS[int(np.argmin(point[:3]))],
               win=int(win),fit_wins=int(repwin.sum()),
               margin=float(point[:3].min()-point[3]),
               group_wins=int((paired[:,3]<paired[:,:3].min(1)).sum()),
               max_error=float(peak))
    for i,m in enumerate(d.METHODS):
        row[m]=point[i]
        row["p95_"+m]=np.quantile(np.sqrt(paired[:,i]),.95)
    row["w_mean"]=w.mean()
    row["w05"],row["w95"]=np.quantile(w,[.05,.95])
    for k in range(4):
        row[f"w{k+1}"]=w[...,k].mean()
    for name in d.REFS:
        k=d.METHODS.index(name)
        gap=boot[:,k]-boot[:,3]
        low,high=np.quantile(gap,[.025,.975])
        change=scores[:,k]-scores[:,3]
        row["D_"+name]=point[k]-point[3]
        row["lo_"+name],row["hi_"+name]=low,high
        row["nfit_"+name]=int(np.sum(change>0))
        row["min_"+name],row["max_"+name]=change.min(),change.max()
        if "group" in row:
            if row["group"]=="outside":
                bounds=np.quantile(gap,[.00625,.99375])
                fixed=np.quantile(conditional[:,k]-conditional[:,3],[.00625,.99375])
            else:
                bounds=fixed=("","")
            row["adjlo_"+name],row["adjhi_"+name]=bounds
            row["fixedlo_"+name],row["fixedhi_"+name]=fixed
    return row,scores

def summarize(out):
    keys,loss,weights,tail=raw(out)
    dual,tests=counts()
    cells,summary,fits=[],[],[]
    def one(row,idx,tag):
        l=loss[idx].mean(axis=0)
        boot=np.sqrt(dual@l[:,:,:5].reshape(-1,5))
        cond=np.sqrt(tests@l.mean(0)[:,:5]) if tag=="outside" else None
        a,scores=statistics(row,l,weights[idx],tail[idx].max(),boot,cond)
        if "group" in a:
            summary.append(a)
        else:
            cells.append(a)
        for r,score in enumerate(scores):
            fits.append(dict(group=tag,fit=r+1,**dict(zip(d.METHODS,score))))
    for tag,ids in groups(keys):
        one(dict(group=tag,cells=len(ids)),ids,tag)
    for k,(i,j,snr) in enumerate(keys):
        tag=f"{d.NAMES[i]}_{d.LOAD[j]}_{snr}"
        one(dict(length=d.NAMES[i],load=d.LOAD[j],snr=snr,outside=int(i in OUTSIDE)),[k],tag)
    assert len(cells)==175 and sum(c["outside"] for c in cells)==105
    for name,rows in [("summary",summary),("cells",cells),("fits",fits)]:
        d.write_csv(out/(name+".csv"),rows)
    for r in summary:
        if r["group"] in ("outside","inside","anchor","all"):
            print(r["group"],{k:round(r[k],5) for k in d.METHODS},"wins",r["fit_wins"])
    print("Cross-cell wins",sum(c["win"] for c in cells),sum(c["win"]*c["outside"] for c in cells))

if __name__=="__main__":
    with threadpool_limits(limits=1):
        summarize(Path(sys.argv[1]) if len(sys.argv)>1 else d.OUT)
