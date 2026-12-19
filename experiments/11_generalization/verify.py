"""Recompute errors directly from saved spectra and export band diagnostics."""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from src.data.frequency import check_generalization_grid
out = root / "results/11_generalization"
import json
cfg = json.loads((root / "configs/dataset.yaml").read_text(encoding="utf8"))
with (root / "datasets" / cfg["healthy"] / "samples.csv").open(encoding="utf-8-sig") as file:
    samples = list(csv.DictReader(file))
train = [s for s in samples if s["split"] == "train"]
test = [s for s in samples if s["split"] == "test"]
outside = set()
for key in ("load_ohm", "length_m"):
    values = [float(s[key]) for s in train]
    lo, hi = min(values), max(values)
    outside.update(int(s["family_id"]) for s in test if not lo <= float(s[key]) <= hi)
with (out / "summary.csv").open() as file:
    rows = list(csv.DictReader(file))
assert len(rows) == 14
bands = []
for row in rows:
    case = row["case"]
    data = loadmat(root / "datasets/processed/generalization" / (case + ".mat"),
                   squeeze_me=True)
    check_generalization_grid(data)
    with np.load(out / (case + ".npz")) as d:
        np.testing.assert_array_equal(d["Z"], data["Z"].T)
        np.testing.assert_array_equal(d["ids"], [int(s["sample_id"]) for s in test])
        np.testing.assert_array_equal(d["families"], [int(s["family_id"]) for s in test])
        np.testing.assert_array_equal(d["snrs"], cfg["snr_db"])
        pred, z, fam = d["pred"], d["Z"], d["families"]
    assert pred.shape == (7, 90, 928)
    mask = np.ones(90, bool)
    if row["subset"] == "strict":
        mask = ~np.isin(fam, list(outside))
    assert len(np.unique(fam[mask])) == int(row["n"])
    diff = pred[:, mask] - z[mask]
    squared = diff.real**2 + diff.imag**2
    rmse = np.sqrt(squared.mean())
    relative = 100 * np.linalg.norm(diff) / (np.sqrt(7) * np.linalg.norm(z[mask]))
    np.testing.assert_allclose([rmse, relative],
                               [float(row["rmse_ohm"]), float(row["relative_pct"])],
                               rtol=1e-11)
    if mask.all():
        freq = data["f"][data["rows"].astype(int)-1]
        for idx in np.split(np.arange(928), 4):
            bands.append([case, freq[idx[0]], freq[idx[-1]], np.sqrt(squared[..., idx].mean())])
with (out / "bands.csv").open("w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["case", "first_hz", "last_hz", "rmse_ohm"])
    writer.writerows(bands)
print("Verified 14 aggregate rows and exported 28 band scores.")
