"""Exploratory 20 dB replication of the proposed adjacent-length comparison."""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.features.statistical import band_stats
from src.training import regression
from src.utils import paths

TRAIN, VALID, INNER, OUTER = np.split(np.arange(690), [420, 510, 600])
REGIONS = {"inside": INNER, "outside": OUTER}


def validate(d):
    """Demand the proposed family and pair structure before scoring anything."""
    h, y = d["H"].T, d["Z"].T
    if h.shape != (690, 928) or y.shape != h.shape or d["features"].shape != (690, 8):
        raise ValueError("Unexpected pilot dimensions")
    for key in ("H", "Z", "features", "diagnostics", "measured", "length_m", "load_ohm"):
        if not np.isfinite(d[key]).all():
            raise ValueError(f"Nonfinite {key}")
    np.testing.assert_array_equal(d["freq_hz"], np.arange(64, 1920, 2) * 15625)
    np.testing.assert_array_equal(d["group_id"], np.repeat(np.r_[1:301, 256:301], 2))
    np.testing.assert_array_equal(d["load_ohm"][INNER], d["load_ohm"][OUTER])
    length, load = d["length_m"], d["load_ohm"]
    np.testing.assert_array_equal(length[::2], length[1::2])
    for ids, lo, hi in [(TRAIN, 500, 900), (VALID, 500, 900), (INNER, 800, 900), (OUTER, 900, 1000)]:
        if not np.all((lo <= length[ids]) & (length[ids] < hi)):
            raise ValueError("Out-of-range length")
    if (len(np.unique(length)) != 345 or len(np.unique(d["noise_seed"])) != len(h)
            or (load[::2] == load[1::2]).any() or load.min() < 25 or load.max() > 100):
        raise ValueError("Duplicated length, seed or invalid load pair")
    if (d["snr"] != 20 or np.max(abs(d["measured"] - 20)) >= 0.1
            or not np.all(d["diagnostics"][:, 0] == 1)):
        raise ValueError("Check SNR and VMD convergence")
    return h, y


def designs(h, vmd):
    """P preserves group size but removes the physical adjacency of the bands."""
    def scale(x):
        return regression.normalize(x, TRAIN)

    a = scale(np.c_[h.real, h.imag])
    db = 20 * np.log10(np.maximum(abs(h), 1e-12))
    stats = scale(band_stats(db))
    global_stats = scale(np.c_[db.mean(1), db.std(1)])

    def add(block):
        return np.c_[a, block] / np.sqrt(2)

    yield from dict(A=a, E=add(stats), D=add(scale(vmd)), S=stats, G=add(global_stats)).items()
    seed = paths.config("training")["seed"]
    for j in range(20):
        perm = np.random.default_rng(seed+j).permutation(db.shape[1])
        yield f"P{j:02d}", add(scale(band_stats(db[:, perm])))


def contrasts(losses, draws):
    """Resample a pair jointly across regions, methods and both loads."""
    records = []
    for ref in ("A", "D", "P00", "mean", "S", "G", "P_pool"):
        candidate = "E"
        def gain(region):
            a, b = losses[ref, region], losses[candidate, region]
            return (np.sqrt(a.mean()) - np.sqrt(b.mean()),
                    np.sqrt(a[draws].mean(1)) - np.sqrt(b[draws].mean(1)))

        inner, outer = gain("inside"), gain("outside")
        interaction = (outer[0] - inner[0], outer[1] - inner[1])
        for region, (point, boot) in zip(("inside", "outside", "outside_minus_inside"),
                                        (inner, outer, interaction)):
            lo, hi = np.percentile(boot, [2.5, 97.5])
            records.append(dict(ref=ref, candidate=candidate, region=region,
                                gain_ohm=point, low=lo, high=hi))
    return records


def main():
    d = loadmat(paths.PROCESSED / "length_pilot.mat", squeeze_me=True)
    h, y = validate(d)
    out = paths.result("13_length_pilot")
    grid, selected = [], {}
    for key, x in designs(h, d["features"]):
        rows = [dict(model=key, **r) for r in regression.validation_grid(x, y, TRAIN, VALID)]
        selected[key] = min(rows, key=lambda row: row["rmse_ohm"])
        grid.extend(rows)
    # Both regions use the same model selected exclusively on validation.
    held = np.r_[INNER, OUTER]
    preds = {"mean": np.broadcast_to(y[TRAIN].mean(0), (len(held), y.shape[1]))}
    for key, x in designs(h, d["features"]):
        w = selected[key]["width"]
        preds[key] = regression.predict(
            regression.kernel(x, TRAIN, TRAIN, w), regression.kernel(x, TRAIN, held, w),
            y[TRAIN], selected[key]["lam"],
        )
    summary, losses = [], {}
    for key, prediction in preds.items():
        for (region, ids), pred in zip(REGIONS.items(), np.split(prediction, 2)):
            squared = abs(pred - y[ids]) ** 2
            losses[key, region] = squared.reshape(45, 2, -1).mean((1, 2))
            row = selected.get(key, {})
            summary.append(dict(model=key, region=region, width=row.get("width"),
                                lam=row.get("lam"), validation=row.get("rmse_ohm"),
                                rmse_ohm=np.sqrt(squared.mean()),
                                band1_rmse_ohm=np.sqrt(squared[:, :232].mean()),
                                negative_real_fraction=(pred.real < 0).mean()))
    # Pool squared losses, never the predictions. Permutations are not new pairs.
    for region in REGIONS:
        losses["P_pool", region] = np.mean(
            [losses[f"P{j:02d}", region] for j in range(20)], axis=0)
        summary.append(dict(model="P_pool", region=region,
                            rmse_ohm=np.sqrt(losses["P_pool", region].mean())))
    cfg = paths.config("generalization")
    draws = np.random.default_rng(cfg["bootstrap_seed"]).integers(45, size=(cfg["bootstrap_draws"], 45))
    results = contrasts(losses, draws)
    np.savez(out / "predictions.npz", group=d["group_id"][held], truth=y[held],
             length_m=d["length_m"][held], load_ohm=d["load_ohm"][held], **preds)
    for name, rows in [("validation_grid", grid), ("summary", summary), ("contrasts", results)]:
        with (out / f"{name}.csv").open("w", encoding="utf8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    print((out / "summary.csv").read_text())
    print((out / "contrasts.csv").read_text())


if __name__ == "__main__":
    main()
