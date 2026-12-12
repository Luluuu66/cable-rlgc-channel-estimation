"""Check all saved predictions and estimate paired test-family changes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import paths
from ablation import base, OUT, save, np, csv
from itertools import permutations


def read(file):
    with (OUT / file).open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def main():
    obs, (tr, va, te), y, x, v = base.load()
    stats = np.split(obs["H_est_db"].T, 4, axis=1)
    s = np.column_stack([fn(b, axis=1) for fn in (np.mean, np.std) for b in stats])
    f = v["features"]
    blocks = [[x], [x, f[:, :4]], [x, f[:, 4:]], [x, f], [x, s], [f]]
    grid = read("validation_grid.csv")
    metrics = read("metrics.csv")
    keys = "ABCDEF"
    for name, arrays in zip(keys, blocks):
        rows = [r for r in grid if r["model"] == name]
        assert len(rows) == len({(r["width"], r["lam"]) for r in rows}) == 77
        best = min(rows, key=lambda r: float(r["rmse_ohm"]))
        w, lam = float(best["width"]), float(best["lam"])
        gram = np.zeros((600, 600))
        for a in arrays:
            z = (a - a[tr].mean(0)) / a[tr].std(0)
            gram += (z @ z.T) / (a.shape[1] * len(arrays))
        diag = gram.diagonal()
        k = np.exp((2 * gram - diag[:, None] - diag) / (2 * w * w))
        mat = np.ones((421, 421))
        mat[0, 0] = 0
        mat[1:, 1:] = k[np.ix_(tr, tr)] + lam * np.eye(420)
        coef = np.linalg.solve(mat, np.vstack((np.zeros_like(y[0]), y[tr])))
        for split, ids in [("validation", va), ("test", te)]:
            r = next(r for r in metrics if r["model"] == name and r["split"] == split)
            assert float(r["width"]) == w and float(r["lam"]) == lam
            p = coef[0] + k[np.ix_(ids, tr)] @ coef[1:]
            with np.load(OUT / (split + ".npz")) as data:
                np.testing.assert_array_equal(y[ids], data["truth"])
                np.testing.assert_allclose(p, data[name], atol=1e-8, rtol=0)
                print(name, split, abs(p - data[name]).max())
            np.testing.assert_allclose(
                np.sqrt(np.mean(abs(p - y[ids]) ** 2)), float(r["rmse_ohm"]), rtol=1e-9
            )
    with np.load(OUT / "test.npz") as d:
        ids = d["family"]
        group = np.array([np.flatnonzero(ids == g) for g in np.unique(ids)])
        assert group.shape == (45, 2)
        mse = {k: (abs(d[k] - d["truth"]) ** 2).mean(1)[group].mean(1) for k in keys}
    draws = np.random.default_rng(paths.config("training")["seed"]).integers(
        0, 45, (paths.config("training")["resamples"], 45)
    )
    pairs = []
    for ref, k in permutations(keys, 2):
        a, b = mse[ref], mse[k]
        lo, hi = np.percentile(
            100 * (1 - np.sqrt(b[draws].mean(1) / a[draws].mean(1))), [2.5, 97.5]
        )
        pairs.append(
            dict(
                ref=ref,
                model=k,
                won=int((b < a).sum()),
                pct=100 * (1 - np.sqrt(b.mean() / a.mean())),
                low=lo,
                high=hi,
            )
        )
    save("paired.csv", pairs)
    save(
        "families.csv",
        [
            dict(family=int(g), **{k: np.sqrt(mse[k][i]) for k in keys})
            for i, g in enumerate(np.unique(ids))
        ],
    )


if __name__ == "__main__":
    main()
