"""Matched-SNR fits and transfer from a single frozen 20 dB model."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import paths
import csv
import numpy as np
from scipy.io import loadmat
from scipy.spatial.distance import cdist
from scipy.linalg import solve

ROOT = Path(__file__).resolve().parent
from src.training import regression as base
from src.features.statistical import designs

OUT = paths.result("03_snr")
LEVELS = [20, 0, 5, 10, 15, 25, 30]
KEYS = "ADE"


def write(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def blocks(h, v):
    db = 20 * np.log10(np.maximum(abs(h), 1e-12))
    b = db.reshape(len(h), 4, 232)
    return [np.c_[h.real, h.imag], v, np.c_[b.mean(2), b.std(2)]]


def transform(parts, ref, tr):
    norm = []
    for x, r in zip(parts, ref):
        sd = r[tr].std(0)
        assert np.all(sd > 0)
        norm.append((x - r[tr].mean(0)) / sd / np.sqrt(x.shape[1]))
    return dict(A=norm[0], D=np.hstack(norm[:2]) / np.sqrt(2), E=np.hstack(norm[::2]) / np.sqrt(2))


def rbf(q, x, w):
    return np.exp(-cdist(q, x, "sqeuclidean") / (2 * w * w))


def fit(x, y, w, lam):
    k = rbf(x, x, w)
    k.flat[:: len(x) + 1] += lam
    m = np.ones((len(x) + 1, len(x) + 1))
    m[0, 0] = 0
    m[1:, 1:] = k
    return np.linalg.solve(m, np.vstack((np.zeros_like(y[0]), y)))


def main():
    a, (tr, va, te), y, raw, v = base.load()
    ref = blocks(a["H_est"].T, v["features"])
    frozen = {}
    grid, summary, diagnostics = [], [], []
    for snr in LEVELS:
        d = loadmat(paths.PROCESSED / f"snr/data_{snr:02d}.mat", squeeze_me=True)
        assert d["snr"] == snr and np.array_equal(a["sample_id"], d["sample_id"])
        np.testing.assert_array_equal(a["freq_hz"], d["freq_hz"])
        h = d["H"].T
        assert np.isfinite(h).all() and np.isfinite(d["features"]).all()
        diag = d["diagV"]
        diagnostics.append(
            dict(
                snr=snr,
                minimum=d["measured"].min(),
                maximum=d["measured"].max(),
                converged=int((diag[:, 0] == 1).sum()),
                median_iter=np.median(diag[:, 1]),
                max_iter=diag[:, 1].max(),
                median_residual=np.median(diag[:, 2]),
            )
        )
        parts = blocks(h, d["features"])
        xs = transform(parts, parts, tr)
        transfer = transform(parts, ref, tr)
        if snr == 20:
            np.testing.assert_allclose(h, a["H_est"].T, atol=1e-12, rtol=0)
            old = designs(a, raw, v["features"], tr)
            for key in KEYS:
                np.testing.assert_allclose(xs[key], old[key], atol=1e-11, rtol=0)
        saved = {}
        for key in KEYS:
            x = xs[key]
            cand = []
            for w in base.WIDTHS:
                k = rbf(x[tr], x[tr], w)
                q = rbf(x[va], x[tr], w)
                for lam in base.LAMBDAS:
                    p = base.predict(k, q, y[tr], lam)
                    cand.append(
                        dict(snr=snr, model=key, width=w, lam=lam, **base.metrics(y[va], p))
                    )
            grid.extend(cand)
            best = min(cand, key=lambda r: r["rmse_ohm"])
            w, lam = best["width"], best["lam"]
            coef = fit(x[tr], y[tr], w, lam)
            check = coef[0] + rbf(x[va], x[tr], w) @ coef[1:]
            np.testing.assert_allclose(
                base.metrics(y[va], check)["rmse_ohm"], best["rmse_ohm"], rtol=1e-9
            )
            matched = (x[tr], w, lam, coef)
            if snr == 20:
                frozen[key] = matched
            for mode, (tx, width, l, c), test in [
                ("matched", matched, x[te]),
                ("fixed20", frozen[key], transfer[key][te]),
            ]:
                q = rbf(test, tx, width)
                pred = c[0] + q @ c[1:]
                direct = base.predict(rbf(tx, tx, width), q, y[tr], l)
                np.testing.assert_allclose(pred, direct, rtol=0, atol=1e-7)
                if snr == 20:
                    with np.load(paths.result("02_ablation") / "test.npz") as prev:
                        np.testing.assert_allclose(pred, prev[key], atol=1e-7, rtol=0)
                saved[mode + "_" + key] = pred
                summary.append(
                    dict(
                        snr=snr,
                        mode=mode,
                        model=key,
                        width=width,
                        lam=l,
                        max_kernel_median=np.median(q.max(1)),
                        **base.metrics(y[te], pred),
                    )
                )
        np.savez_compressed(
            OUT / f"test_{snr:02d}.npz",
            sample_id=a["sample_id"][te],
            family=a["family_id"][te],
            freq_hz=a["freq_hz"],
            truth=y[te],
            **saved,
        )
        print(
            snr,
            diagnostics[-1]["converged"],
            [round(s["rmse_ohm"], 4) for s in summary[-6:]],
            flush=True,
        )
    write("metrics.csv", summary)
    write("diagnostics.csv", diagnostics)
    write("validation_grid.csv", grid)


if __name__ == "__main__":
    main()
