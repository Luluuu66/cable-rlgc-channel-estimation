"""Continue the frozen E learning curve with 300-sample increments and per-load residuals."""
import sys
import csv
import time
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.linalg.lapack import dpotrf

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from src.features.statistical import band_stats
from src.utils import paths
from src.data.frequency import OUTPUT_HZ, require_axis
from src.training import mixed

import json, tempfile
total = int(sys.argv[1])
assert total in (2400,3000,3300,3600)
prior = 1200 if total==2400 else total-300
previous = root / f"datasets/healthy/v2_{prior}_32sym"
folder = root / f"datasets/healthy/v2_{total}_32sym"
out = paths.result("12_learning_curve/extended3600")
old = np.load(out.parent / "extended2400/loss.npz")
cfg = paths.config("generalization")
assert cfg["width"] == 2 and cfg["lam"] == 1e-6
a = loadmat(folder / "labels.mat", squeeze_me=True)
require_axis(a["freq_hz"], OUTPUT_HZ, f"{folder.name} labels Hz")
y, fam = a["Z_in"].T, a["family_id"]
assert y.shape == (total,928) and np.isfinite(y).all()
np.testing.assert_array_equal(fam, np.repeat(np.arange(1,total//2+1),2))
np.testing.assert_array_equal(a["sample_id"], np.arange(1,total+1))
np.testing.assert_array_equal(y[:prior], loadmat(previous/"labels.mat")["Z_in"].T)
with (folder/"samples.csv").open(encoding="utf-8-sig") as fp:
    rows = list(csv.DictReader(fp))
with (previous/"samples.csv").open(encoding="utf-8-sig") as fp:
    orig = list(csv.DictReader(fp))
for before,after in zip(orig,rows):
    for key in before:
        assert before[key]==after[key] or float(before[key])==float(after[key])
splits = json.loads((folder/"split.json").read_text())["assignments"]
assert [r["family_id"] for r in splits]==list(range(1,total//2+1))
assert [r["split"] for r in rows]==[r["split"] for r in splits for _ in range(2)]
tags = np.array([r["split"] for r in rows])
assert tags.tolist() == [r["split"] for r in orig]+["train"]*(total-prior)
length, load = np.array([[float(r[k]) for r in rows] for k in ("length_m","load_ohm")])
assert len(set(length)) == total//2 and np.all(length[::2]==length[1::2])
assert np.all((length>=500)&(length<=1000)) and np.all((load>=25)&(load<=100))
assert np.all(load[::2]!=load[1::2])
tr = np.flatnonzero(tags=="train")
va = np.flatnonzero(tags=="validation")
np.testing.assert_array_equal(fam[va],np.repeat(old["validation"],2))
assert len(tr)==total-180 and len(va)==90 and sum(tags=="test")==90
assert not set(fam[tr]).intersection(fam[va])
stream = np.random.RandomState(20261005).rand(6,3,300)
np.testing.assert_array_equal(length,np.repeat(500+500*stream[:,0].ravel(),2)[:total])
np.testing.assert_array_equal(load,(25+75*stream[:,1:].transpose(0,2,1).ravel())[:total])
np.testing.assert_array_equal([int(r["family_id"]) for r in rows],fam)
np.testing.assert_array_equal([int(r["sample_id"]) for r in rows],a["sample_id"])
np.testing.assert_array_equal(mixed.S,old["snr"])
print("New ranges",[(x[prior:].min(),x[prior:].max()) for x in (length,load)],flush=True)

def features(x):
    seeds = []
    for j,s in enumerate(mixed.S):
        name = f"data_{s:02d}.mat"
        d = loadmat(folder/name,squeeze_me=True)
        for key in ("sample_id","family_id","freq_hz"):
            np.testing.assert_array_equal(d[key],a[key])
        h = d["H"].T
        assert s==d["snr"] and np.isfinite(h).all()
        np.testing.assert_array_equal(h[:prior],loadmat(previous/name)["H"].T)
        assert np.max(abs(d["measured"]-s)) < 0.1
        np.testing.assert_array_equal(d["noise_seed"],[int(r["noise_seed"])+1000*((s-20)//5) for r in rows])
        seeds.extend(d["noise_seed"])
        x[j,:,:928],x[j,:,928:1856] = h.real,h.imag
        x[j,:,1856:] = band_stats(20*np.log10(np.maximum(abs(h),1e-12)))
    assert len(set(seeds))==total*7
    return x

# Uncentered Gaussian kernel with a free intercept, checked against the prior
# centered implementation. Only lower tiles are saved.
def blocked_solve(x,norms,kernel,rhs,scratch):
    """Left-looking tiled Cholesky. Store only lower tiles on disk."""
    from scipy.linalg.blas import dgemm, dtrsm, dsyrk
    width = 2560
    blocks = [slice(i,min(i+width,len(x))) for i in range(0,len(x),width)]
    def tile(i,j,mode='r'):
        shape = tuple(blocks[k].stop-blocks[k].start for k in (i,j))
        return np.memmap(scratch/f"L{i}_{j}.dat",mode=mode,dtype="float64",shape=shape,order="F")
    def update(c,a,b):
        return dgemm(-1,a,b,beta=1,c=c,trans_b=True,overwrite_c=True)
    result = []
    for i,si in enumerate(blocks):
        yblock = rhs[si].copy(order="F")
        for j,sj in enumerate(blocks[:i+1]):
            t = kernel(x[sj],x[si],norms[sj],norms[si]).T
            if i==j:
                np.fill_diagonal(t,1+cfg["lam"])
                for k in range(j):
                    t = dsyrk(-1,tile(i,k),beta=1,c=t,lower=True,overwrite_c=True)
                t,info = dpotrf(t,lower=True,overwrite_a=True,clean=0)
                assert info==0
                yblock = dtrsm(1,t,yblock,lower=True,overwrite_b=True)
            else:
                for k in range(j):
                    t = update(t,tile(i,k),tile(j,k))
                t = dtrsm(1,tile(j,j),t,side=1,lower=True,trans_a=True,overwrite_b=True)
                yblock = dgemm(-1,t,result[j],beta=1,c=yblock,overwrite_c=True)
            dest = tile(i,j,"w+")
            dest[:] = t
            del dest,t
        result.append(yblock)
        print("Cholesky rows",si.stop,flush=True)
    for i in reversed(range(len(blocks))):
        for j in range(i+1,len(blocks)):
            result[i] = dgemm(-1,tile(j,i),result[j],trans_a=True,beta=1,c=result[i],overwrite_c=True)
        result[i] = dtrsm(1,tile(i,i),result[i],lower=True,trans_a=True,overwrite_b=True)
    return np.vstack(result)

def evaluate(ids,X,scratch):
    n = 7*len(ids)
    x = np.memmap(scratch/"train.dat",mode="w+",shape=(n,1864),dtype="float64")
    for j in range(7):
        x[j*len(ids):(j+1)*len(ids)] = X[j,ids]
    v = X[:,va].reshape(-1,1864).copy()
    mu = x.mean(0)
    x -= mu
    v -= mu
    sd = np.sqrt(np.einsum("ij,ij->j",x,x)/n)
    sd[sd==0] = 1
    sd[:1856] *= np.sqrt(2*1856)
    sd[1856:] *= np.sqrt(2*8)
    x /= sd
    v /= sd
    norms = np.einsum("ij,ij->i",x,x)
    def kernel(left,right,nl,nr):
        z = left @ right.T
        z *= -2
        z += nl[:,None]
        z += nr
        np.maximum(z,0,out=z)
        z *= -0.5/cfg["width"]**2
        return np.exp(z,out=z)
    q = np.memmap(scratch/"rhs.dat",mode="w+",shape=(len(v)+1,n),dtype="float64")
    q[-1] = 1
    for i in range(0,len(v),96):
        b = v[i:i+96]
        q[i:i+len(b)] = kernel(b,x,np.einsum("ij,ij->i",b,b),norms)
    sol = blocked_solve(x,norms,kernel,q.T,scratch)
    del x
    # Constrain each prediction's weights to sum to one.
    w = sol.T.reshape(len(q),7,len(ids)).sum(1)
    weights = w[:-1] + (1-w[:-1].sum(1,keepdims=True))*(w[-1]/w[-1].sum())
    np.testing.assert_allclose(weights.sum(1),1,atol=1e-9)
    pred = weights @ y[ids]
    return pred.reshape(7,90,928)-y[va]

def main(scratch):
    x = np.memmap(scratch/"features.dat",mode="w+",shape=(7,total,1864),dtype="float64")
    features(x)
    start = time.time()
    residual = evaluate(tr,x,scratch)
    loss = (abs(residual)**2).reshape(7,45,2,928).mean((2,3))
    assert np.isfinite(loss).all()
    if total<=3000:
        ref = old["mse"][0,-1] if total==2400 else np.load(out.parent/"extended3000/stage_3000.npz")["mse"]
        np.testing.assert_allclose(loss,ref,rtol=1e-6,atol=1e-9)
    np.savez(out/f"stage_{total}.npz",mse=loss,validation=old["validation"],snr=mixed.S,
             train=tr,val_rows=va,residual=residual)
    print(total,"RMSE",np.sqrt(loss.mean()),"seconds",round(time.time()-start,2),flush=True)

if __name__=="__main__":
    with tempfile.TemporaryDirectory(prefix="cable_curve_",dir="D:/" if "--scratch-d" in sys.argv else None) as tmp:
        main(Path(tmp))

