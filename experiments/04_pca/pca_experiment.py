import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import paths

import numpy as np
import sys, csv

root = Path(__file__).resolve().parent
from src.training import regression as base

old = paths.result("02_ablation")
out = paths.result("04_pca")
out.mkdir(exist_ok=True)


def save(file, rows):
    with (out / file).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


a, (tr, va, te), y, raw, v = base.load()
h = base.normalize(raw, tr)
xs, variance = {}, []
for label, z in [("db", a["H_est_db"].T), ("complex", raw)]:
    mu = z[tr].mean(0)
    u, s, vt = np.linalg.svd(z[tr] - mu, full_matrices=False)
    score = (z - mu) @ vt[:8].T
    np.testing.assert_allclose(score[tr], u[:, :8] * s[:8], atol=1e-9)
    np.testing.assert_allclose(vt[:8] @ vt[:8].T, np.eye(8), atol=1e-10)
    ratios = s ** 2 / (s ** 2).sum()
    for i in range(8):
        variance.append(
            dict(source=label, pc=i + 1, ratio=ratios[i], cumulative=ratios[: i + 1].sum())
        )
    np.savez(out / (label + ".npz"), center=mu, axes=vt[:8], scores=score, variance=ratios)
    pc = base.normalize(score, tr)
    xs[label] = pc
    xs["H_" + label] = np.hstack((h, pc)) / np.sqrt(2)
    print(label, variance[-1], flush=True)
save("variance.csv", variance)
grid, selected = [], {}
for key, x in xs.items():
    rows = []
    for w in base.WIDTHS:
        k = base.kernel(x, tr, tr, w)
        q = base.kernel(x, tr, va, w)
        for lam in base.LAMBDAS:
            p = base.predict(k, q, y[tr], lam)
            rows.append(dict(model=key, width=w, lam=lam, **base.metrics(y[va], p)))
    selected[key] = min(rows, key=lambda r: r["rmse_ohm"])
    grid.extend(rows)
save("validation_grid.csv", grid)
summary = []
for split, idx in [("validation", va), ("test", te)]:
    with np.load(old / (split + ".npz")) as d:
        np.testing.assert_array_equal(d["sample_id"], a["sample_id"][idx])
        np.testing.assert_array_equal(d["truth"], y[idx])
        preds = {k: d[k] for k in "ADEF"}
    for key, x in xs.items():
        w, lam = selected[key]["width"], selected[key]["lam"]
        k = base.kernel(x, tr, tr, w)
        q = base.kernel(x, tr, idx, w)
        p = base.predict(k, q, y[tr], lam)
        mat = np.ones((421, 421))
        mat[0, 0] = 0
        mat[1:, 1:] = k + lam * np.eye(420)
        c = np.linalg.solve(mat, np.vstack([np.zeros_like(y[0]), y[tr]]))
        np.testing.assert_allclose(p, c[0] + q @ c[1:], atol=1e-7, rtol=0)
        preds[key] = p
    for key, p in preds.items():
        best = selected.get(key, {})
        summary.append(
            dict(
                split=split,
                model=key,
                width=best.get("width"),
                lam=best.get("lam"),
                **base.metrics(y[idx], p)
            )
        )
    np.savez_compressed(
        out / (split + ".npz"),
        truth=y[idx],
        sample_id=a["sample_id"][idx],
        family=a["family_id"][idx],
        **preds
    )
save("metrics.csv", summary)
families = a["family_id"][te]
ix = np.array([np.where(families == g)[0] for g in np.unique(families)])
assert ix.shape == (45, 2)
draw = np.random.default_rng(paths.config("training")["seed"]).integers(
    0, 45, (paths.config("training")["resamples"], 45)
)
e = {k: (abs(p - y[te]) ** 2).mean(1)[ix].mean(1) for k, p in preds.items()}
pairs = []
for k in xs:
    for ref in "ADEF":
        r, t = e[ref], e[k]
        delta = 100 * (1 - np.sqrt(t[draw].mean(1) / r[draw].mean(1)))
        lo, hi = np.percentile(delta, [2.5, 97.5])
        pairs.append(
            dict(
                model=k,
                ref=ref,
                won=int((t < r).sum()),
                pct=100 * (1 - np.sqrt(t.mean() / r.mean())),
                low=lo,
                high=hi,
            )
        )
save("paired.csv", pairs)
print((out / "metrics.csv").read_text())
