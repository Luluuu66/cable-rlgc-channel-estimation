"""Run from the project root in cable-ml. Keep test families out of all fits and scores."""
import csv
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/11_generalization"))
from run import fit, mixed, CFG

OUT = ROOT / "results/12_learning_curve"
OUT.mkdir(exist_ok=True, parents=True)
sizes = np.arange(30, 211, 30)
reps = 20
a, tr, va, te, y, h, db, _ = mixed.data()
f = a["family_id"]
groups, vg, tg = [np.unique(f[i]) for i in (tr, va, te)]
assert (len(groups), len(vg), len(tg)) == (210, 45, 45)
assert len(np.unique(f)) == 300 and np.all(np.unique(f, return_counts=True)[1] == 2)
assert len(np.unique(np.r_[groups, vg, tg])) == 300

def index(ids):
    return np.concatenate([ids + j * len(y) for j in range(len(mixed.S))])

raw = h[index(va)]
H = raw[:, :928] + 1j * raw[:, 928:]
order = np.argsort(f[va])
def evaluate(ids):
    ti = index(ids)
    pred = fit(h[ti], db[ti], y[ids])(H)
    loss = np.mean(abs(pred.reshape(-1, len(va), 928) - y[va])**2, axis=-1)
    return loss[:, order].reshape(len(mixed.S), 45, 2).mean(-1)

mse = np.empty((reps, len(sizes), len(mixed.S), len(vg)))
mse[:, -1] = evaluate(tr)
with (mixed.OUT / "mix_E_grid.csv").open() as file:
    best = min(csv.DictReader(file), key=lambda row: float(row["validation_rmse"]))
assert all(CFG[k] == float(best[k]) for k in ("width", "lam"))
np.testing.assert_allclose(np.sqrt(mse[0,-1].mean()), float(best["validation_rmse"]), rtol=1e-6)
print("Full validation verified", np.sqrt(mse[0,-1].mean()), flush=True)
perms = np.array([np.random.default_rng(20261218+r).permutation(groups) for r in range(reps)])
for r, perm in enumerate(perms):
    for j, n in enumerate(sizes[:-1]):
        ids = tr[np.isin(f[tr], perm[:n])]
        assert len(ids) == 2*n
        mse[r,j] = evaluate(ids)
    print(r+1, np.sqrt(mse[r].mean((1,2))), flush=True)
assert np.isfinite(mse).all()
np.savez(OUT/"loss.npz", mse=mse, sizes=sizes, validation=vg, permutations=perms, snr=mixed.S)
