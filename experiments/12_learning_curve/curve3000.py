"""Continue the frozen E learning curve with 300-sample increments and an optional midpoint sensitivity check."""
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
total = int(sys.argv[1])
assert total in (2700,3000)
prior = total-300
previous = root / f"datasets/healthy/v2_{prior}_32sym"
folder = root / f"datasets/healthy/v2_{total}_32sym"
out = paths.result("12_learning_curve/extended3000")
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
assert tags.tolist() == [r["split"] for r in orig]+["train"]*300
length, load = np.array([[float(r[k]) for r in rows] for k in ("length_m","load_ohm")])
assert len(set(length)) == total//2 and np.all(length[::2]==length[1::2])
assert np.all((length>=500)&(length<=1000)) and np.all((load>=25)&(load<=100))
assert np.all(load[::2]!=load[1::2])
tr = np.flatnonzero(tags=="train")
va = np.flatnonzero(tags=="validation")
np.testing.assert_array_equal(fam[va],np.repeat(old["validation"],2))
assert len(tr)==total-180 and len(va)==90 and sum(tags=="test")==90
assert not set(fam[tr]).intersection(fam[va])
stream = np.random.RandomState(20261005).rand(5,3,300)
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
        x[j] = channel_features(h)
    assert len(set(seeds))==total*7
    return x

def evaluate(ids, x, scratch):
    return validation_loss(ids, x, scratch, y, va, cfg)

def main(scratch):
    x = np.memmap(scratch/"features.dat",mode="w+",shape=(7,total,1864),dtype="float64")
    features(x)
    def run(ids,tag):
        assert np.all(tags[ids]=="train")
        start = time.time()
        loss = evaluate(ids,x,scratch)
        assert np.isfinite(loss).all()
        print(tag, "RMSE",np.sqrt(loss.mean()),"seconds",round(time.time()-start,2),flush=True)
        return loss

    if "--sensitivity" in sys.argv:
        assert total==3000
        rngs = range(20261218,20261223)
        draws = np.array([np.random.default_rng(seed).permutation(np.arange(1201,1501))[:150] for seed in rngs])
        losses = []
        for seed,draw in zip(rngs,draws):
            ids = tr[(fam[tr]<=1200) | np.isin(fam[tr],draw)]
            assert len(ids)==2520
            loss = run(ids,seed)
            losses.append(loss)
            np.save(out/f"draw_{seed}.npy",loss)
        np.savez(out/"sensitivity.npz",draws=draws,mse=losses,seeds=list(rngs))
    else:
        loss = run(tr,total)
        np.savez(out/f"stage_{total}.npz",mse=loss,validation=old["validation"],snr=mixed.S,train=tr)
        if total==2700:
            baseline = run(tr[tr<2400],2400)
            np.testing.assert_allclose(baseline,old["mse"][0,-1],rtol=1e-6,atol=1e-9)
            print("Prior baseline verified",flush=True)

if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))

