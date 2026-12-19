"""Frozen phase-2 design E. Run after generate_cases.m."""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.linalg import solve

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.training import mixed
from src.features.statistical import band_stats
from src.data.preprocessing import fit_normalizer
from src.data.frequency import check_generalization_grid
from src.utils import paths

CFG = paths.config("generalization")
OUT = paths.result("11_generalization")
CASES = ["control", "short", "long", "low", "high", "RL", "RC"]


def save(name, rows):
    with (OUT / (name + ".csv")).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def fit(h, db, y):
    stats = band_stats(db)
    scale_h, scale_stats = fit_normalizer(h), fit_normalizer(stats)
    x = np.c_[scale_h(h), scale_stats(stats)] / np.sqrt(2)
    width = CFG["width"]
    dt = mixed.squared_distances(x, x)
    np.fill_diagonal(dt, 0)
    k, col = mixed.centered(dt, width)
    k.flat[:: len(k) + 1] += CFG["lam"]
    coeff = solve(k, np.tile(np.eye(len(y)), (len(mixed.S), 1)), assume_a="pos")
    mean = y.mean(0)
    residual = y - mean

    def predict(H):
        raw = np.c_[H.real, H.imag]
        bands = band_stats(20 * np.log10(np.maximum(abs(H), 1e-12)))
        query = np.c_[scale_h(raw), scale_stats(bands)] / np.sqrt(2)
        d = mixed.squared_distances(query, x)
        return mean + (mixed.centered(d, width, col)[0] @ coeff) @ residual

    return predict


def score(mse, power):
    return dict(
        rmse_ohm=np.sqrt(mse.mean()),
        relative_pct=100 * np.sqrt(mse.mean() / power.mean()),
    )


def main():
    a, tr, _, te, y, h, db, _ = mixed.data()
    ti = np.concatenate([tr + len(y) * j for j in range(len(mixed.S))])
    predict = fit(h[ti], db[ti], y[tr])
    ref = np.load(mixed.OUT / "mix_E.npz")
    for key in ("width", "lam"):
        assert ref[key] == CFG[key]
    np.testing.assert_array_equal(ref["sample"], a["sample_id"][te])
    np.testing.assert_array_equal(ref["snrs"], mixed.S)
    fam = a["family_id"][te]
    groups = np.unique(fam)
    assert len(groups) == 45
    ix = np.stack([np.flatnonzero(fam == g) for g in groups])
    with (paths.HEALTHY / "samples.csv").open(encoding="utf-8-sig") as f:
        samples = list(csv.DictReader(f))
    loads = np.array([float(s["load_ohm"]) for s in samples])
    lengths = np.array([float(s["length_m"]) for s in samples])
    inside = (loads[te] >= loads[tr].min()) & (loads[te] <= loads[tr].max())
    assert lengths[tr].min() < lengths[te].min() < lengths[te].max() < lengths[tr].max()
    strict = inside[ix].all(1)
    print("Excluded from strict subset", groups[~strict])
    summary, by_snr, families, checks = [], [], [], []
    draw = np.random.default_rng(CFG["bootstrap_seed"]).integers(
        len(groups), size=(CFG["bootstrap_draws"], len(groups))
    )
    for case in CASES:
        d = loadmat(
            paths.PROCESSED / "generalization" / (case + ".mat"), simplify_cells=True
        )
        for key, val in d["c"].items():
            np.testing.assert_array_equal(val, CFG[key])
        np.testing.assert_array_equal(d["ids"], a["sample_id"][te])
        np.testing.assert_array_equal(d["families"], fam)
        np.testing.assert_array_equal(d["snrs"], mixed.S)
        check_generalization_grid(d)
        L, R = d["len"], d["R"]
        if case in ("short", "long"):
            assert L.max() < 500 if case == "short" else L.min() > 1000
        else:
            np.testing.assert_allclose(L, lengths[te])
        if case in ("low", "high"):
            assert R.max() < 25 if case == "low" else R.min() > 100
        else:
            np.testing.assert_allclose(R, loads[te])
        ratio = d["f"] / CFG["reference_hz"]
        np.testing.assert_allclose(
            d["X"], CFG["reactance_ohm"] * {"RL": ratio, "RC": -1 / ratio}.get(case, 0)
        )
        H, z = d["H"].T, d["Z"].T
        pred = predict(H.reshape(-1, 928)).reshape(H.shape)
        assert np.isfinite(pred).all()
        if case == "control":
            seeds = d["seeds"]
            np.testing.assert_allclose(z, y[te], atol=1e-9, rtol=0)
            raw = h.reshape(len(mixed.S), len(y), -1)[:, te]
            np.testing.assert_allclose(
                H, raw[..., :928] + 1j * raw[..., 928:], atol=1e-12, rtol=0
            )
            np.testing.assert_allclose(pred, ref["pred"], atol=1e-6, rtol=0)
            print("max prediction difference", abs(pred - ref["pred"]).max())
        np.testing.assert_array_equal(d["seeds"], seeds)
        np.savez(
            OUT / (case + ".npz"),
            pred=pred,
            Z=z,
            ids=d["ids"],
            families=fam,
            snrs=mixed.S,
        )
        checks.append(
            dict(
                case=case,
                min_m=L.min(),
                max_m=L.max(),
                min_R=R.min(),
                max_R=R.max(),
                H_error=d["audit"][:, 0].max(),
                Z_error=d["audit"][:, 1].max(),
                min_real_Z=d["audit"][:, 2].min(),
                snr_error=abs(d["measured"] - mixed.S).max(),
            )
        )
        # SNR x family x two samples, after frequency averaging
        error = (abs(pred - z) ** 2).mean(-1)[:, ix]
        power = (abs(z) ** 2).mean(-1)[ix]
        mse = error.mean((0, 2))
        if case == "control":
            base = mse
            base_snr = error.mean((1, 2))
            assert round(np.sqrt(base.mean()), 4) == 2.6984
        delta = np.sqrt(mse[draw].mean(1)) - np.sqrt(base[draw].mean(1))
        lo, hi = np.percentile(delta, [2.5, 97.5])
        for subset, mask in [("all", np.ones_like(strict)), ("strict", strict)]:
            result = score(mse[mask], power[mask])
            control = np.sqrt(base[mask].mean())
            summary.append(
                dict(
                    case=case,
                    subset=subset,
                    n=mask.sum(),
                    **result,
                    delta=result["rmse_ohm"] - control,
                    change_pct=100 * (result["rmse_ohm"] / control - 1),
                    ci_low=lo if subset == "all" else "",
                    ci_high=hi if subset == "all" else "",
                    worse=(mse[mask] > base[mask]).sum(),
                    worst_family=groups[mask][mse[mask].argmax()],
                    worst_rmse=np.sqrt(mse[mask].max())
                )
            )
        for j, s in enumerate(mixed.S):
            by_snr.append(
                dict(
                    case=case,
                    snr=s,
                    **score(error[j], power),
                    delta=np.sqrt(error[j].mean()) - np.sqrt(base_snr[j])
                )
            )
        for j, g in enumerate(groups):
            families.append(
                dict(
                    case=case,
                    family=g,
                    strict=strict[j],
                    length=L[ix[j, 0]],
                    R1=R[ix[j, 0]],
                    R2=R[ix[j, 1]],
                    **score(mse[j], power[j]),
                    delta=np.sqrt(mse[j]) - np.sqrt(base[j])
                )
            )
    for name, rows in zip(
        ["summary", "snr", "families", "audit"], [summary, by_snr, families, checks]
    ):
        save(name, rows)


if __name__ == "__main__":
    main()
