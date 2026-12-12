"""Recheck saved spectra via uncentered saddle-point equations and paired resampling."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import paths
import csv
import numpy as np
from run import OUT, load, write

a, (tr, va, te), y, raw, v = load()


def scaled(x):
    return (x - x[tr].mean(0)) / x[tr].std(0) / np.sqrt(x.shape[1])


x = scaled(raw)
xv = np.hstack([x, scaled(v["features"])]) / np.sqrt(2)
with (OUT / "metrics.csv").open() as f:
    rows = list(csv.DictReader(f))
for split, ids in [("validation", va), ("test", te)]:
    with np.load(OUT / (split + ".npz")) as data:
        np.testing.assert_array_equal(data["sample_id"], a["sample_id"][ids])
        np.testing.assert_array_equal(data["truth"], y[ids])
        for row in rows:
            if row["split"] != split:
                continue
            name = row["model"]
            if name == "mean":
                pred = np.tile(y[tr].mean(0), (len(ids), 1))
            else:
                z = xv if name == "vmd_lssvm" else x
                gram = z @ z.T
                if row["width"]:
                    d = np.diag(gram)
                    gram = np.exp((2 * gram - d - d[:, None]) / (2 * float(row["width"]) ** 2))
                system = np.ones((len(tr) + 1, len(tr) + 1))
                system[0, 0] = 0
                system[1:, 1:] = gram[np.ix_(tr, tr)] + float(row["lam"]) * np.eye(len(tr))
                coef = np.linalg.solve(system, np.vstack([np.zeros_like(y[0]), y[tr]]))
                pred = coef[0] + gram[np.ix_(ids, tr)] @ coef[1:]
            np.testing.assert_allclose(pred, data[name], rtol=0, atol=1e-8)
            rmse = np.sqrt(np.mean(np.abs(y[ids] - pred) ** 2))
            np.testing.assert_allclose(rmse, float(row["rmse_ohm"]), rtol=1e-10)
            print(split, name, "max abs diff", np.abs(pred - data[name]).max())

families = a["family_id"][te]
groups = np.array([np.flatnonzero(families == g) for g in np.unique(families)])
assert groups.shape == (45, 2)
draw = np.random.default_rng(paths.config("training")["seed"]).integers(
    0, len(groups), (paths.config("training")["resamples"], len(groups))
)
comparisons = []
with np.load(OUT / "test.npz") as test:
    for base, model in [("mean", "ridge"), ("ridge", "lssvm"), ("lssvm", "vmd_lssvm")]:

        def errors(key):
            return np.mean(np.abs(test[key] - test["truth"]) ** 2, axis=1)[groups].mean(axis=1)

        b, m = errors(base), errors(model)
        improvement = 100 * (1 - np.sqrt(m[draw].mean(1) / b[draw].mean(1)))
        lo, hi = np.percentile(improvement, [2.5, 97.5])
        comparisons.append(
            dict(
                base=base,
                model=model,
                families_won=int((m < b).sum()),
                reduction_pct=100 * (1 - np.sqrt(m.mean() / b.mean())),
                lower_pct=lo,
                upper_pct=hi,
            )
        )
write("paired.csv", comparisons)
print((OUT / "paired.csv").read_text())
