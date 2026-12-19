"""Independently reconstruct the paired statistics from the complex predictions."""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import paths


def main():
    out = paths.ROOT / "results/13_length_pilot"
    data = loadmat(paths.PROCESSED / "length_pilot.mat", squeeze_me=True)

    def read(name):
        with (out / f"{name}.csv").open(encoding="utf8") as file:
            return list(csv.DictReader(file))

    cfg = paths.config("generalization")
    grid = read("validation_grid")
    scores = {(r["model"], r["region"]): r for r in read("summary")}
    models = ["mean", "A", "D", "E", "S", "G"] + [f"P{i:02d}" for i in range(20)]
    if len(grid) != (len(models)-1)*77 or len(scores) != 2*(len(models)+1):
        raise ValueError("Missing pilot fits or scores")
    losses = {}
    with np.load(out / "predictions.npz") as result:
        np.testing.assert_array_equal(result["truth"], data["Z"].T[510:])
        np.testing.assert_array_equal(result["group"], data["group_id"][510:])
        np.testing.assert_array_equal(result["load_ohm"][:90], result["load_ohm"][90:])
        np.testing.assert_array_equal(result["group"][:90], result["group"][90:])
        np.testing.assert_allclose(result["mean"], np.broadcast_to(data["Z"][:, :420].mean(1),
                                                                  result["truth"].shape))
        for name in models:
            delta = result[name] - result["truth"]
            squared = (delta.real**2 + delta.imag**2).mean(1)
            for region, mask in (("inside", result["length_m"] < 900),
                                 ("outside", result["length_m"] >= 900)):
                families = result["group"][mask]
                np.testing.assert_array_equal(np.unique(families), np.arange(256, 301))
                losses[name, region] = np.array([squared[mask][families == g].mean()
                                                 for g in np.unique(families)])
                if name != "mean":
                    best = min((r for r in grid if r["model"] == name), key=lambda r: float(r["rmse_ohm"]))
                    for key in ("width", "lam"):
                        np.testing.assert_equal(scores[name, region][key], best[key])
    for region in ("inside", "outside"):
        losses["P_pool", region] = np.mean([losses[n, region] for n in models if n.startswith("P")], 0)
    for key, values in losses.items():
        np.testing.assert_allclose(np.sqrt(values.mean()), float(scores[key]["rmse_ohm"]), rtol=1e-12)
    draws = np.random.default_rng(cfg["bootstrap_seed"]).integers(45, size=(cfg["bootstrap_draws"], 45))
    # Counts rather than repeated indexing. Last row is the observed sample.
    weights = np.vstack([np.bincount(row, minlength=45) for row in draws] + [np.ones(45)]) / 45
    rmse = {key: np.sqrt(weights @ v) for key, v in losses.items()}
    rows = read("contrasts")
    if len(rows) != 21:
        raise ValueError("Missing paired contrasts")
    for row in rows:
        inside, outside = [rmse[row["ref"], r] - rmse[row["candidate"], r] for r in ("inside", "outside")]
        value = {"inside": inside, "outside": outside, "outside_minus_inside": outside-inside}[row["region"]]
        expected = [float(row[k]) for k in ("gain_ohm", "low", "high")]
        np.testing.assert_allclose([value[-1], *np.quantile(value[:-1], [.025, .975])], expected, atol=1e-12)
    print(f"Verified {len(grid)} candidates, {len(scores)} scores, {len(rows)} paired contrasts.")


if __name__ == "__main__":
    main()
