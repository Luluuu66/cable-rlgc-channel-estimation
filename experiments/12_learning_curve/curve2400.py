"""Continue the frozen E learning curve with 600 additional training families."""
import sys
import csv
import time
from pathlib import Path
import numpy as np
from scipy.io import loadmat

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from src.training.learning_curve import channel_features, validation_loss
from src.utils import paths
from src.data.frequency import OUTPUT_HZ, require_axis
from src.training import mixed

import json, tempfile
previous = root / "datasets/healthy/v2_1200_32sym"
folder = root / "datasets/healthy/v2_2400_32sym"
out = paths.result("12_learning_curve/extended2400")
old = np.load(out.parent / "extended/loss.npz")
cfg = paths.config("generalization")
assert cfg["width"] == 2 and cfg["lam"] == 1e-6
a = loadmat(folder / "labels.mat", squeeze_me=True)
require_axis(a["freq_hz"], OUTPUT_HZ, f"{folder.name} labels Hz")
y, fam = a["Z_in"].T, a["family_id"]
assert y.shape == (2400,928) and np.isfinite(y).all()
np.testing.assert_array_equal(fam, np.repeat(np.arange(1,1201),2))
np.testing.assert_array_equal(a["sample_id"], np.arange(1,2401))
np.testing.assert_array_equal(y[:1200], loadmat(previous/"labels.mat")["Z_in"].T)
with (folder/"samples.csv").open(encoding="utf-8-sig") as fp:
    rows = list(csv.DictReader(fp))
with (previous/"samples.csv").open(encoding="utf-8-sig") as fp:
    orig = list(csv.DictReader(fp))
for before,after in zip(orig,rows):
    for key in before:
        assert before[key]==after[key] or float(before[key])==float(after[key])
splits = json.loads((folder/"split.json").read_text())["assignments"]
assert [r["family_id"] for r in splits]==list(range(1,1201))
assert [r["split"] for r in rows]==[r["split"] for r in splits for _ in range(2)]
tags = np.array([r["split"] for r in rows])
assert tags.tolist() == [r["split"] for r in orig]+["train"]*1200
length, load = np.array([[float(r[k]) for r in rows] for k in ("length_m","load_ohm")])
assert len(set(length)) == 1200 and np.all(length[::2]==length[1::2])
assert np.all((length>=500)&(length<=1000)) and np.all((load>=25)&(load<=100))
assert np.all(load[::2]!=load[1::2])
tr = np.flatnonzero(tags[:1200]=="train")
va = np.flatnonzero(tags=="validation")
np.testing.assert_array_equal(fam[va],np.repeat(old["validation"],2))
np.testing.assert_array_equal(np.unique(fam[tr]), np.sort(np.r_[old["original_permutations"][0],old["permutations"][0]]))
np.testing.assert_array_equal(mixed.S,old["snr"])
print("New ranges",[(x[1200:].min(),x[1200:].max()) for x in (length,load)],flush=True)

def features(x):
    seeds = []
    for j,s in enumerate(mixed.S):
        name = f"data_{s:02d}.mat"
        d = loadmat(folder/name,squeeze_me=True)
        for key in ("sample_id","family_id","freq_hz"):
            np.testing.assert_array_equal(d[key],a[key])
        h = d["H"].T
        assert s==d["snr"] and np.isfinite(h).all()
        np.testing.assert_array_equal(h[:1200],loadmat(previous/name)["H"].T)
        seeds.extend(d["noise_seed"])
        x[j] = channel_features(h)
    assert len(set(seeds))==16800
    return x

def evaluate(ids, x, scratch):
    return validation_loss(ids, x, scratch, y, va, cfg)

def main(scratch):
    x = np.memmap(scratch/"features.dat",mode="w+",shape=(7,2400,1864),dtype="float64")
    features(x)
    base = evaluate(tr,x,scratch)
    np.testing.assert_allclose(base,old["mse"][0,-1],rtol=1e-6,atol=1e-9)
    print("Verified original",np.sqrt(base.mean()),flush=True)
    sizes = np.array([510,660,810,960,1110])
    perms = np.array([np.random.default_rng(20261218+r).permutation(np.arange(601,1201)) for r in range(5)])
    mse = np.empty((len(perms),len(sizes),7,45))
    mse[:,0] = base
    for j in [4,1,2,3]:
        n = sizes[j]
        for r,perm in enumerate(perms[:1 if n==1110 else len(perms)]):
            ids = np.r_[tr,np.flatnonzero(np.isin(fam,perm[:n-510]))]
            assert len(ids)==2*n and np.all(tags[ids]=="train")
            start = time.time()
            mse[r,j] = evaluate(ids,x,scratch)
            assert np.isfinite(mse[r,j]).all()
            print(n,r+1,np.sqrt(mse[r,j].mean()),round(time.time()-start,2),flush=True)
        if n==1110:
            mse[:,j] = mse[0,j]
        np.save(out/f"loss_{n}.npy",mse[:,j])
    np.savez(out/"loss.npz",mse=mse,sizes=sizes,validation=old["validation"],snr=mixed.S,permutations=perms)

if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))

