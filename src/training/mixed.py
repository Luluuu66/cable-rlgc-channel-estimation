import sys, csv, time
import numpy as np
from scipy.io import loadmat
from src.training import regression as base
from src.features.channel import features
from src.models.classical.lssvm import rbf_from_distance
from src.utils import paths

ROOT = paths.ROOT / "experiments/03_snr/mixed"
OUT = paths.result("03_snr/mixed")
S = paths.DATASET["snr_db"]
KEYS = ["A", "B", "C", "D", "E", "F", "db", "H_db", "complex", "H_complex"]


def save(name, rows):
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def data():
    a, (tr, va, te), y, _, _ = base.load()
    hs, vs = [], []
    for s in S:
        d = loadmat(paths.PROCESSED / f"snr/data_{s:02d}.mat", squeeze_me=True)
        assert d["snr"] == s and np.all(d["diagV"][:, 0] == 1)
        np.testing.assert_array_equal(a["sample_id"], d["sample_id"])
        np.testing.assert_array_equal(a["freq_hz"], d["freq_hz"])
        hs.append(d["H"].T)
        vs.append(d["features"])
    h = np.vstack(hs)
    return (
        a,
        tr,
        va,
        te,
        y,
        np.c_[h.real, h.imag],
        20 * np.log10(np.maximum(abs(h), 1e-12)),
        np.vstack(vs),
    )


def squared_distances(a, b):
    """Pairwise squared distances without an extra full-size temporary."""
    norms = (a * a).sum(1)
    right = norms if a is b else (b * b).sum(1)
    d = a @ b.T
    d *= -2
    # Retain the original addition order for the ill-conditioned RBF fits.
    for i in range(0, len(a), 256):
        d[i:i+256] += norms[i:i+256, None] + right
    return np.maximum(d, 0, out=d)


def dist(x, i, j):
    left = x[i]
    return squared_distances(left, left if i is j else x[j])


def centered(d, w, col=None):
    k = rbf_from_distance(d, w)
    if col is None:
        col = k.mean(0)
    k -= k.mean(1, keepdims=True)
    k -= col
    k += col.mean()
    return k, col


def main(level, feature_builder=features, out=OUT, check_previous=True, dataset=None):
    a, tr, va, te, y, h, db, v = data() if dataset is None else dataset
    mix = level == "mix"
    units = S if mix else [int(level)]
    inds = lambda ids, ss: np.concatenate([ids + 600 * S.index(s) for s in ss])
    ti, vi = inds(tr, units), inds(va, units)
    # The same 420 target spectra repeat for each SNR. Work in their span.
    y0 = y[tr].mean(0)
    real = lambda z: np.hstack((z.real, z.imag))
    yt = real(y[tr] - y0)
    yv = np.tile(real(y[va] - y0), (len(units), 1))
    gram = yt @ yt.T
    cross = yv @ yt.T
    yy = (yv ** 2).sum()
    xs, var = feature_builder(h, db, v, ti)
    save(out / (level + "_variance.csv"), [var])
    print(level, var, flush=True)
    for name, x in xs.items():
        file = out / f"{level}_{name}.npz"
        t = time.time()
        dt = dist(x, ti, ti)
        np.fill_diagonal(dt, 0)
        dv = dist(x, vi, ti)
        candidates = []
        for w in base.WIDTHS:
            k, col = centered(dt, w)
            ev, U = np.linalg.eigh(k)
            assert ev.min() > -1e-8
            q, _ = centered(dv, w, col)
            P = q @ U
            R = U.reshape(len(units), 420, -1).sum(0).T
            for lam in base.LAMBDAS:
                W = (P / (ev + lam)) @ R
                mse = (yy + np.sum((W @ gram - 2 * cross) * W)) / (len(vi) * 928)
                candidates.append(dict(width=w, lam=lam, validation_rmse=np.sqrt(mse)))
        save(out / f"{level}_{name}_grid.csv", candidates)
        best = min(candidates, key=lambda r: r["validation_rmse"])
        w, l = best["width"], best["lam"]
        from scipy.linalg import solve

        k, col = centered(dt, w)
        k.flat[:: len(ti) + 1] += l
        coeff = solve(k, np.tile(np.eye(420), (len(units), 1)), assume_a="pos")
        W = centered(dv, w, col)[0] @ coeff
        val = np.sqrt(np.sum((W @ yt - yv) ** 2) / (len(vi) * 928))
        np.testing.assert_allclose(val, best["validation_rmse"], rtol=1e-6)
        tests = S if level in ("mix", "20") else units
        idx = inds(te, tests)
        Q = centered(dist(x, idx, ti), w, col)[0]
        pred = y0 + (Q @ coeff) @ (y[tr] - y0)
        assert np.all(np.isfinite(pred))
        if check_previous and level == "20":
            ref = "02_ablation" if name in "ABCDEF" else "04_pca"
            with np.load(paths.result(ref) / "test.npz") as prev:
                np.testing.assert_allclose(
                    pred.reshape(7, 90, -1)[4], prev[name], atol=1e-6, rtol=0
                )
        np.savez(
            file,
            **best,
            snrs=tests,
            pred=pred.reshape(len(tests), 90, -1),
            sample=a["sample_id"][te],
        )
        print(level, name, round(val, 5), round(time.time() - t, 1), flush=True)
