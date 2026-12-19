"""Independent equation, score and resampling checks. Never selects models."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

import simulation as s
from prepare import OUT
from run import locked, shard
from models import FIXED


def read(out, name):
    with (out/name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def ref_features(train, h):
    a = np.vstack((train, h))
    db = np.split(20*np.log10(np.maximum(abs(a), 1e-12)), 4, axis=1)
    features = [np.c_[a.real, a.imag],
                np.stack([method(b, axis=1) for method in (np.mean, np.std) for b in db], axis=1)]
    def transform(t):
        first = t[:len(train)]
        return (t-first.mean(0))/first.std(0)/np.sqrt(2*t.shape[1])
    return np.column_stack([transform(x) for x in features])


def reference(train, z, h, params):
    """Augmented KKT, load-independent weights and explicit unit phasors."""
    v = ref_features(train, h)
    n = len(train)
    d = cdist(v, v[:n], "sqeuclidean")
    base = z.mean(0)
    results = []
    for k, (width, lam) in enumerate(params):
        gram = np.exp(-d/(2*width**2))
        mat = np.ones((n+1, n+1))
        mat[:n, :n] = gram[:n]+np.eye(n)*lam
        mat[-1, -1] = 0.
        rhs = np.vstack((gram[n:].T, np.ones((1, len(h)))))
        weights = solve(mat, rhs, assume_a="sym")[:-1].T
        np.testing.assert_allclose(weights.sum(1), 1, atol=2e-8, rtol=0)
        if k == 0:
            value = weights@z
        else:
            target = (z-base)*(train.conj()/abs(train))**2
            value = base+(weights@target)*(h/abs(h))**2
        results.append(value)
    # Direct 2 by 2 normal equations, plus per-frequency QR/SVD spot checks.
    zz = train**2
    design = np.stack((np.ones_like(zz), zz), axis=2).transpose(1, 0, 2)
    D = design.conj().transpose(0, 2, 1)
    beta = np.linalg.solve(D@design, D@z.T[..., None])[..., 0]
    for k in [0, 231, 232, 464, 927]:
        via_lstsq = np.linalg.lstsq(design[k], z[:, k], rcond=None)[0]
        np.testing.assert_allclose(via_lstsq, beta[k], rtol=1e-8, atol=1e-8)
    results.append(beta[:, 0]+beta[:, 1]*h**2)
    return np.array(results)


def ref_truth(lengths, resistances, kind):
    f = s.FREQ[s.BINS]
    x = -25*1e7/f if kind == "RC" else 25*f/1e7 if kind == "RL" else 0
    load = resistances[:, None]+1j*x
    arg = s.GAMMA[s.BINS]*lengths[:, None]
    a, b = np.cosh(arg), np.sinh(arg)
    z = s.ZC[s.BINS]
    return (a*load+z*b)/(b/z*load+a)


def main(out):
    (dev, lengths, quantiles), params = locked(out)
    complete = json.loads((out/"complete.json").read_text())
    grid = read(out, "grid.csv")
    assert len(grid) == s.REPS*7*154
    cells = read(out, "cells.csv")
    assert len(cells) == 350
    summary = read(out, "summary.csv")
    index = {(r["arm"], r["group"]): r for r in summary}
    checked = 0
    worst = 0.
    powers = []
    c1, c2 = [], []
    # Rebuild selected predictions from the augmented linear system in every fit.
    for rep in range(s.REPS):
        for t, snr in enumerate(s.SNR):
            name = shard(rep, snr)
            assert s.sha(out/name) == complete[name]
            for pos, key in enumerate([0, 2]):
                keep = [r for r in grid if (int(r["fit"]), int(r["snr"]), int(r["k"]))
                        == (rep+1, snr, key)]
                assert len(keep) == 77
                opt = min(keep, key=lambda x: float(x["rmse"]))
                assert params[rep][t][pos] == [float(opt["width"]), float(opt["lam"])]
            with np.load(out/name) as part:
                err = part["mse"]
                powers.append(float(part["standardized_power"]))
                assert err.shape == (5, 5, 2, 3, 180, 2) and np.isfinite(err).all()
                assert np.isfinite(part["bin_1MHz"]).all()
                assert (part["sha256"] != b"").all()
                c2.append(err[[0, 3, 4], :, 0].mean((0, 1, 4)))
                if snr == 20:
                    c1.append(err[3, 0, 0].mean(-1))
                    ll, rr = s.test_design(lengths, quantiles, 3, 0)
                    actual = ref_truth(ll, rr, "R")
                    stored = part["C1_spectra"].astype(complex)
                    scores = np.sqrt((abs(stored-actual)**2).mean(axis=2))
                    np.testing.assert_allclose(scores, np.sqrt(err[3, 0, 0].reshape(3, -1)),
                                               rtol=0, atol=3e-6)
                if t != rep+1:
                    continue
                i, j = (rep+3) % 5, rep
                hh = s.query(lengths, quantiles, i, j, snr)
                ids = np.array([0, 1, 91, 182, 358, 359])
                ll, rr = s.test_design(lengths, quantiles, i, j)
                actual = ref_truth(ll[ids], rr[ids], s.LOAD[j])
                for ai, level in enumerate([20, snr]):
                    train, z, _, _ = s.development(dev, rep, level)
                    pair = params[rep][t] if ai else [FIXED, FIXED]
                    reference_y = reference(train, z, hh[ids], pair)
                    rmse = np.sqrt((abs(reference_y-actual)**2).mean(axis=-1))
                    saved = np.sqrt(err[i, j, ai].reshape(3, -1)[:, ids])
                    diff = np.max(abs(saved-rmse))
                    assert diff < 1e-6, diff
                    worst = max(worst, diff)
                    checked += rmse.size
    # Re-aggregate all cells from the raw two-load statistics.
    for t, snr in enumerate(s.SNR):
        parts = []
        for rep in range(s.REPS):
            with np.load(out/shard(rep, snr)) as f:
                parts.append(f["mse"])
        total = np.sqrt(np.mean(parts, axis=(0, 5, 6)))
        for r in cells:
            if int(r["snr"]) != snr:
                continue
            i = [a for a, b in s.LENGTH].index(int(r["length"].split("-")[0]))
            j = s.LOAD.index(r["load"])
            actual = total[i, j, s.ARM.index(r["arm"])]
            np.testing.assert_allclose([float(r[k]) for k in s.METHOD], actual, rtol=1e-12)
    # Direct indexing instead of the multinomial count matrix in evaluate.py.
    draws = s.stream(6).integers(0, s.BLOCKS, size=(10000, s.BLOCKS))
    for label, losses in [("C1", c1), ("C2", c2)]:
        aggregate = np.mean(losses, axis=0)
        row = index["fixed20", label]
        for k, method in enumerate(s.METHOD):
            np.testing.assert_allclose(np.sqrt(aggregate[k].mean()), float(row[method]), atol=1e-10)
        boot = [np.sqrt(a[draws].mean(1)) for a in aggregate]
        for k in [0, 2]:
            name = s.METHOD[k]
            ci = np.percentile(boot[k]-boot[1], [.625, 99.375])
            target = [float(row[f"adjusted_{side}_{name}"]) for side in ("lo", "hi")]
            np.testing.assert_allclose(ci, target, rtol=0, atol=1e-10)
    result = dict(cells=len(cells), shard_files=len(complete), checks=checked,
                  C1_full_curves=len(c1)*3*s.BLOCKS*2, adjusted_intervals=4,
                  max_rmse_diff=float(worst), standardized_power=[min(powers), max(powers)],
                  evaluated_files={n:s.sha(out/n) for n in ["summary.csv", "cells.csv", "fits.csv",
                                   "rotation.csv", "complete.json", "inference.json"]})
    (out/"verified.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main(Path(sys.argv[1]) if len(sys.argv)>1 else OUT)
