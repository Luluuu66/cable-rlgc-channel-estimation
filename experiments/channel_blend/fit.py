"""Fit all five replicates and seal them before opening test observations."""
from pathlib import Path
import platform
import sys
import time
import joblib
import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_limits

import design as d
from blend import Hybrid,build,ratio,moments,mix,Experts,weights
from verify import reference

def preflight(dev,lengths):
    proof=dict(design=d.audit(dev,lengths),physics=d.check_physics(),pilot=d.check_pilot())
    assert proof["pilot"]["status"]=="passed"
    h,z=d.base_data(dev[0],0)
    ch,cz=d.calibration(dev[0],0)
    sample=ch[::330]
    e,p,b,features=Experts(h,z).evaluate(sample)
    ref=reference(h,z,sample,[d.FIXED]*2)
    diff=float(abs(np.array([e,p,b])-ref).max())
    assert diff<1e-6 and features.shape==(len(sample),34)
    q=np.tile([0.,.2,.8,1.],(len(sample),1))
    n,a=moments(mix(p,b,q),p,b)
    np.testing.assert_allclose(ratio(n,a),q,rtol=0,atol=1e-10)
    np.testing.assert_array_equal(ratio(n,np.zeros_like(a)),np.zeros_like(q))
    n,a=moments(cz[::330],p,b)
    opt=ratio(n,a)
    minima=mix(p,b,opt)
    err=lambda v: (abs(v-cz[::330])**2).reshape(len(sample),4,-1).mean(2)
    assert np.all(err(minima)<=np.minimum(err(p),err(b))+1e-10)
    proof.update(expert_check=diff, ground_truth_projection=True)
    return proof

def main(out):
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Start with an empty directory for a new fit")
    source=d.fingerprints()
    dev,ll,q=d.design()
    audit=preflight(dev,ll)
    print("Preflight passed",audit,flush=True)
    d.save_design(out,dev,ll,q)
    details=[]
    for r in range(d.REPS):
        t=time.perf_counter()
        bundle=build(dev[r],r)
        path=out/f"model{r+1}.joblib"
        joblib.dump(bundle,path,compress=0)
        # Only internal, freshly generated bundles are loaded.
        model=Hybrid(joblib.load(path))
        h=bundle["h"][:9].copy()
        k=d.rng(23,r)
        h+=.001*(k.standard_normal(h.shape)+1j*k.standard_normal(h.shape))
        pred,w=model.predict(h)
        single,u=model.predict(h[:1])
        np.testing.assert_allclose(pred[:1],single,atol=1e-6,rtol=0)
        np.testing.assert_allclose(w[:1],u,atol=1e-11,rtol=0)
        shuffled=np.arange(len(h))[::-1]
        other,wp=model.predict(h[shuffled])
        np.testing.assert_allclose(w,wp[shuffled],rtol=0,atol=1e-11)
        np.testing.assert_allclose(pred,other[shuffled],rtol=0,atol=1e-6)
        assert np.isfinite(pred).all() and w.min()>=0 and w.max()<=1
        details.append(dict(fit=r+1, fixed=bundle["fixed"].ravel().tolist(),
                            independent_queries=True,bytes=path.stat().st_size))
        print(f"Fit {r+1} saved, {time.perf_counter()-t:.1f}s",flush=True)
        del bundle,model
    assert d.fingerprints()==source
    meta=dict(version="v1",seed=d.SEED,python=platform.python_version(),numpy=np.__version__,
              scipy=scipy.__version__,sklearn=sklearn.__version__,joblib=joblib.__version__,
              checks=audit, models=details, inputs=source,
              files={f.name:d.sha(f) for f in sorted(out.iterdir()) if f.is_file()})
    d.dump(out/"locked.json",meta)
    print("Sealed",d.sha(out/"locked.json"),flush=True)

if __name__=="__main__":
    with threadpool_limits(limits=1):
        main(Path(sys.argv[1]) if len(sys.argv)>1 else d.OUT)
