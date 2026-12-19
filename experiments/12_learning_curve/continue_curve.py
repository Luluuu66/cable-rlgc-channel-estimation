"""Continue the frozen E learning curve with 300 additional training families."""
import sys
import csv
import time
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.linalg.lapack import dpotrf, dpotrs

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from src.features.statistical import band_stats
from src.utils import paths
from src.data.frequency import OUTPUT_HZ, require_axis
from src.training import mixed

folder = root / "datasets/healthy/v2_1200_32sym"
out = paths.result("12_learning_curve/extended")
old = np.load(out.parent / "loss.npz")
cfg = paths.config("generalization")
assert cfg["width"] == 2 and cfg["lam"] == 1e-6
a = loadmat(folder / "labels.mat", squeeze_me=True)
require_axis(a["freq_hz"], OUTPUT_HZ, f"{folder.name} labels Hz")
y, fam = a["Z_in"].T, a["family_id"]
assert y.shape == (1200,928) and np.isfinite(y).all()
np.testing.assert_array_equal(fam, np.repeat(np.arange(1,601),2))
np.testing.assert_array_equal(a["sample_id"], np.arange(1,1201))
np.testing.assert_array_equal(y[:600], loadmat(paths.HEALTHY/"labels.mat")["Z_in"].T)
with (folder/"samples.csv").open(encoding="utf-8-sig") as fp:
    rows = list(csv.DictReader(fp))
with (paths.HEALTHY/"samples.csv").open(encoding="utf-8-sig") as fp:
    orig = list(csv.DictReader(fp))
tags = np.array([r["split"] for r in rows])
assert tags.tolist() == [r["split"] for r in orig]+["train"]*600
length, load = np.array([[float(r[k]) for r in rows] for k in ("length_m","load_ohm")])
assert len(set(length)) == 600 and np.all(length[::2]==length[1::2])
assert np.all((length>=500)&(length<=1000)) and np.all((load>=25)&(load<=100))
assert np.all(load[::2]!=load[1::2])
tr = np.flatnonzero(tags[:600]=="train")
va = np.flatnonzero(tags=="validation")
np.testing.assert_array_equal(fam[va],np.repeat(old["validation"],2))
np.testing.assert_array_equal(np.unique(fam[tr]), np.sort(old["permutations"][0]))
np.testing.assert_array_equal(mixed.S,old["snr"])
print("New ranges",[(x[600:].min(),x[600:].max()) for x in (length,load)],flush=True)

def features():
    x = np.empty((7,1200,1864))
    seeds = []
    for j,s in enumerate(mixed.S):
        name = f"data_{s:02d}.mat"
        d = loadmat(folder/name,squeeze_me=True)
        for key in ("sample_id","family_id","freq_hz"):
            np.testing.assert_array_equal(d[key],a[key])
        h = d["H"].T
        assert s==d["snr"] and np.isfinite(h).all()
        np.testing.assert_array_equal(h[:600],loadmat(paths.PROCESSED/"snr"/name)["H"].T)
        seeds.extend(d["noise_seed"])
        x[j,:,:928],x[j,:,928:1856] = h.real,h.imag
        x[j,:,1856:] = band_stats(20*np.log10(np.maximum(abs(h),1e-12)))
    assert len(set(seeds))==8400
    return x

X = features()
def evaluate(ids):
    # Same normalized features and centered Gaussian kernel as experiment 11.
    # Solve against validation kernels by symmetry to limit peak memory.
    x = np.ascontiguousarray(X[:,ids].reshape(-1,1864))
    v = X[:,va].reshape(-1,1864).copy()
    mu,sd = x.mean(0),x.std(0)
    sd[sd==0]=1
    sd[:1856] *= np.sqrt(2*1856)
    sd[1856:] *= np.sqrt(2*8)
    for z in (x,v):
        z -= mu
        z /= sd
    norm = np.einsum("ij,ij->i",x,x)
    q = v @ x.T
    k = x @ x.T
    del x
    for mat,left in ((k,norm),(q,np.einsum("ij,ij->i",v,v))):
        mat *= -2
        mat += norm
        mat += left[:,None]
        np.maximum(mat,0,out=mat)
        if mat is k:
            np.fill_diagonal(mat,0)
        mat *= -0.5/cfg["width"]**2
        np.exp(mat,out=mat)
    col = k.mean(0)
    for mat in (k,q):
        mat -= mat.mean(1,keepdims=True)
        mat -= col
        mat += col.mean()
    k.flat[::len(k)+1] += cfg["lam"]
    factor,info = dpotrf(k.T,lower=1,overwrite_a=1,clean=0)
    assert info==0
    sol,info = dpotrs(factor,q.T,lower=1,overwrite_b=1)
    assert info==0
    del k,factor
    w = sol.T.reshape(len(q),7,len(ids)).sum(1)
    mean = y[ids].mean(0)
    pred = mean + w @ (y[ids]-mean)
    err = abs(pred.reshape(7,90,928)-y[va])**2
    return err.reshape(7,45,2,928).mean((2,3))

sizes = np.array([240,300,360,420,480,510])
perms = np.array([np.random.default_rng(20261218+r).permutation(np.arange(301,601)) for r in range(20)])
mse = np.empty((20,len(sizes),7,45))
base = evaluate(tr)
np.testing.assert_allclose(base,old["mse"][0,-1],rtol=1e-7)
print("Verified original",np.sqrt(base.mean()),flush=True)
for j in [5,0,1,2,3,4]:
    n = sizes[j]
    for r,perm in enumerate(perms[:1 if n==510 else 20]):
        ids = np.r_[tr,np.flatnonzero(np.isin(fam,perm[:n-210]))]
        assert len(ids)==2*n and np.all(tags[ids]=="train")
        start = time.time()
        mse[r,j] = evaluate(ids)
        assert np.isfinite(mse[r,j]).all()
        print(n,r+1,np.sqrt(mse[r,j].mean()),round(time.time()-start,2),flush=True)
    if n==510:
        mse[:,j] = mse[0,j]
    np.save(out/f"loss_{n}.npy",mse[:,j])
np.savez(out/"loss.npz",mse=np.concatenate([old["mse"],mse],axis=1),
         sizes=np.r_[old["sizes"],sizes],validation=old["validation"],snr=mixed.S,
         permutations=perms,original_permutations=old["permutations"])

