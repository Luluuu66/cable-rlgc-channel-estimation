"""Export the preselected first fit to self-contained non-pickle NumPy arrays."""
from pathlib import Path
import sys
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
import design as d
from blend import Hybrid
from models import inputs
from predict import Predictor

def export(out):
    dev,_,_=d.frozen(out)
    bundle=joblib.load(out/"model1.joblib")
    original=Hybrid(bundle)
    experts=original.experts
    alpha,offset=experts.linear[1]
    fields=dict(training_features=experts.base.x,base=experts.base.base,
                alpha=alpha,intercept=offset,width=d.FIXED[0],
                a=experts.h2[0],c=experts.h2[1],freq_hz=d.sim.FREQ[d.sim.BINS])
    for key,x in zip(("raw","stats"),inputs(bundle["h"])):
        fields[key+"_mu"]=x.mean(0)
        fields[key+"_sd"]=np.where(x.std(0)>0,x.std(0),1)
    trees=[tree.tree_ for group in bundle["main"] for tree in group.estimators_]
    roots=np.cumsum([0]+[t.node_count for t in trees[:-1]]).astype("i4")
    fields.update(roots=roots,depth=max(t.max_depth for t in trees),
                  value=np.concatenate([t.value[:,0,0] for t in trees]),
                  feature=np.concatenate([t.feature for t in trees]).astype("i4"),
                  threshold=np.concatenate([t.threshold for t in trees]))
    for side in ("left","right"):
        children=[]
        for root,t in zip(roots,trees):
            rel=getattr(t,"children_"+side)
            children.append(np.where(rel<0,np.arange(len(rel)),rel)+root)
        fields[side]=np.concatenate(children).astype("i4")
    dest=out/"hybrid_fit1.npz"
    if not dest.exists():
        with dest.open("xb") as f:
            np.savez(f,**fields)
    pure=Predictor(dest)
    for k,v in fields.items():
        np.testing.assert_array_equal(pure.params[k],v)
    ch,_=d.calibration(dev[0],0)
    sample=ch[::7]
    ref,w=original.predict(sample)
    y,u=pure.predict(sample)
    np.testing.assert_allclose(w,u,atol=1e-11,rtol=0)
    np.testing.assert_allclose(ref,y,atol=1e-6,rtol=0)
    ys,us=pure.predict(sample[0])
    np.testing.assert_allclose(ys,y[:1],atol=1e-6,rtol=0)
    np.testing.assert_allclose(us,u[:1],atol=1e-11,rtol=0)
    print("Portable export passed",dest,d.sha(dest),len(y),float(abs(y-ref).max()),flush=True)

if __name__=="__main__":
    with threadpool_limits(limits=1):
        export(Path(sys.argv[1]) if len(sys.argv)>1 else d.OUT)
