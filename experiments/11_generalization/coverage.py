"""Exploratory transfer of the fixed learning-curve model to the old stress cases.

This deliberately scores the previously inspected test families. The separate
learning-curve scripts in experiment 12 continue to score validation only.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile
import traceback
from time import perf_counter

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.data_loader import load
from src.training.learning_curve import channel_features, predict_e
from src.utils import paths
from src.data.frequency import check_generalization_grid

SNR = paths.DATASET["snr_db"]
CASES = ("control", "short", "RC")
TOTALS = (600, 1200, 2400, 3000)


def read_extension(a, base_y, total, scratch):
    folder = paths.HEALTHY.parent / f"v2_{total}_32sym"
    labels = loadmat(folder / "labels.mat", squeeze_me=True)
    y = labels["Z_in"].T
    family = np.repeat(np.arange(1, total//2+1), 2)
    np.testing.assert_array_equal(labels["family_id"], family)
    np.testing.assert_array_equal(labels["sample_id"], np.arange(1, total+1))
    np.testing.assert_array_equal(labels["freq_hz"], a["freq_hz"])
    np.testing.assert_array_equal(y[:600], base_y)
    with (folder / "samples.csv").open(encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    np.testing.assert_array_equal([int(r["family_id"]) for r in rows], family)
    expected = json.loads(paths.SPLIT.read_text())["assignments"]
    np.testing.assert_array_equal([r["split"] for r in rows],
                                  [r["split"] for r in expected for _ in range(2)] + ["train"]*(total-600))
    lengths = np.array([float(r["length_m"]) for r in rows])
    np.testing.assert_array_equal(lengths[::2], lengths[1::2])
    if len(np.unique(lengths)) != total//2 or not np.isfinite(y).all():
        raise ValueError("Invalid family lengths or labels")
    seeds = np.array([int(r["noise_seed"]) for r in rows])
    features = np.memmap(scratch / "coverage.dat", mode="w+", dtype=np.float64,
                         shape=(len(SNR), len(y), 2*y.shape[1]+8))
    streams = []
    for j, snr in enumerate(SNR):
        name = f"data_{snr:02d}.mat"
        d = loadmat(folder / name, squeeze_me=True)
        for key in ("sample_id", "family_id", "freq_hz"):
            np.testing.assert_array_equal(d[key], labels[key])
        np.testing.assert_array_equal(d["noise_seed"], seeds + 1000*((snr-20)//5))
        np.testing.assert_array_equal(d["H"][:, :600],
                                      loadmat(paths.PROCESSED / "snr" / name, variable_names=["H"])["H"])
        if d["snr"] != snr or not np.all(abs(d["measured"] - snr) < .1):
            raise ValueError(f"SNR mismatch in {name}")
        streams.extend(d["noise_seed"])
        features[j] = channel_features(d["H"].T)
    if len(set(streams)) != features.shape[0]*features.shape[1]:
        raise ValueError("Repeated SNR seed")
    return y, features


def read_cases(a, test, base_y, cfg):
    cases = {}
    for case in CASES:
        d = loadmat(paths.PROCESSED / "generalization" / f"{case}.mat", simplify_cells=True)
        np.testing.assert_array_equal(d["ids"], a["sample_id"][test])
        np.testing.assert_array_equal(d["families"], a["family_id"][test])
        np.testing.assert_array_equal(d["snrs"], SNR)
        check_generalization_grid(d)
        for key, value in d["c"].items():
            np.testing.assert_array_equal(value, cfg[key])
        if case == "control":
            np.testing.assert_allclose(d["Z"].T, base_y[test], rtol=0, atol=1e-9)
            seeds = d["seeds"]
        np.testing.assert_array_equal(d["seeds"], seeds)
        cases[case] = (np.stack([channel_features(h) for h in d["H"].T]), d["Z"].T)
    return cases


def reference(total):
    root = paths.ROOT / "results/12_learning_curve"
    filename = {600: "loss.npz", 1200: "extended/loss.npz",
                2400: "extended2400/loss.npz", 3000: "extended3000/stage_3000.npz"}[total]
    with np.load(root / filename) as record:
        np.testing.assert_array_equal(record["snr"], SNR)
        return record["validation"], record["mse"] if total == 3000 else record["mse"][0, -1]


def run(scratch, through):
    cfg = paths.config("generalization")
    a, (train, valid, test), base_y, _, _ = load()
    out = paths.result(f"11_generalization/coverage_{through}")
    y, features = read_extension(a, base_y, through, scratch)
    cases = {"validation": (features[:, valid], y[valid]), **read_cases(a, test, base_y, cfg)}
    families = {name: a["family_id"][valid if name == "validation" else test] for name in cases}
    for fam in families.values():
        np.testing.assert_array_equal(fam, np.repeat(np.unique(fam), 2))
    summary, baseline = [], {}
    draw = np.random.default_rng(cfg["bootstrap_seed"]).integers(45, size=(cfg["bootstrap_draws"], 45))
    for total in TOTALS:
        if total > through:
            break
        start = perf_counter()
        ids = np.r_[train, np.arange(600, total)]
        preds = predict_e(features, ids, y, [data[0] for data in cases.values()], cfg, scratch)
        for (case, (_, z)), pred in zip(cases.items(), preds, strict=True):
            pred = pred.reshape(len(SNR), len(z), -1)
            err = abs(pred - z)**2
            mse = err.reshape(len(SNR), 45, 2, -1).mean((2, 3))
            if case == "validation":
                ref_fam, ref_mse = reference(total)
                np.testing.assert_array_equal(families[case][::2], ref_fam)
                np.testing.assert_allclose(mse, ref_mse, rtol=1e-6, atol=1e-9)
            elif total == 600:
                with np.load(out.parent / f"{case}.npz") as ref:
                    np.testing.assert_allclose(pred, ref["pred"], rtol=0, atol=1e-6)
            loss = mse.mean(0)
            ref = baseline.setdefault(case, loss)
            gain = np.sqrt(ref[draw].mean(1)) - np.sqrt(loss[draw].mean(1))
            lo, hi = np.percentile(gain, [2.5, 97.5])
            rmse = np.sqrt(loss.mean())
            summary.append(dict(total=total, train_families=len(ids)//2, case=case,
                                rmse_ohm=rmse, gain_vs_600=np.sqrt(ref.mean())-rmse,
                                low=lo, high=hi, improved=int(sum(loss < ref)),
                                band1_rmse_ohm=np.sqrt(err[..., :232].mean()),
                                mean_baseline=np.sqrt(np.mean(abs(z - y[ids].mean(0))**2))))
            np.savez(out / f"{case}_{total}.npz", mse=mse, family=families[case][::2], snr=SNR,
                     band1=summary[-1]["band1_rmse_ohm"], mean_baseline=summary[-1]["mean_baseline"])
            print(total, case, rmse, flush=True)
        print("seconds", round(perf_counter()-start, 2), flush=True)
    with (out / "summary.csv").open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, help="Parent of an automatically cleaned temporary folder")
    parser.add_argument("--through", type=int, choices=TOTALS[1:], default=3000)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.scratch, prefix="xlpe_coverage_") as tmp:
        try:
            run(Path(tmp), args.through)
        except Exception as error:
            # Windows cannot unlink mappings kept alive by exception frames.
            traceback.clear_frames(error.__traceback__)
            raise
