import csv, json
import numpy as np
from scipy.io import loadmat
from src.data.frequency import check_metadata, check_observation_grid
from src.utils.paths import HEALTHY as DATA, PROCESSED, SPLIT


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def load():
    meta = json.loads((DATA / "validation.json").read_text(encoding="utf8"))
    check(meta["all_checks_pass"], "data validation")
    check_metadata(meta)
    a, b = [loadmat(DATA / (name + ".mat"), squeeze_me=True) for name in ("observations", "labels")]
    check_observation_grid(a)
    for key in ("sample_id", "condition_id", "family_id", "freq_hz", "bin_zero_based"):
        check(np.array_equal(a[key], b[key]), key)
    with (DATA / "samples.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for key in ("sample_id", "condition_id", "family_id"):
        check(np.array_equal(a[key], [int(r[key]) for r in rows]), key + " CSV")
    split = json.loads((DATA / "split.json").read_text())
    check(split == json.loads(SPLIT.read_text()), "split differs from frozen family allocation")
    groups = {r["family_id"]: r["split"] for r in split["assignments"]}
    tags = np.array([groups[g] for g in a["family_id"]])
    check(np.array_equal(tags, [r["split"] for r in rows]), "split mismatch")
    indices = [np.flatnonzero(tags == s) for s in ("train", "validation", "test")]
    check(
        [len(i) for i in indices] == [420, 90, 90]
        and len(np.unique(a["sample_id"])) == 600
        and len(groups) == 300
        and np.all(np.unique(a["family_id"], return_counts=True)[1] == 2),
        "split sizes",
    )
    h, y = a["H_est"].T, b["Z_in"].T
    check(
        h.shape == y.shape == (600, 928)
        and np.isfinite(h).all()
        and np.isfinite(y).all()
        and b["z_unit"] == "ohm",
        "spectra",
    )
    v = loadmat(PROCESSED / "vmd.mat", squeeze_me=True, struct_as_record=False)
    check(v["settings"].NumIMFs == 4, "healthy v2 expects 4 VMD modes")
    check(
        np.array_equal(v["obs"].sample_id, a["sample_id"])
        and np.array_equal(v["obs"].H_est_db, a["H_est_db"]),
        "stale VMD",
    )
    check(
        v["features"].shape == (600, 8)
        and np.isfinite(v["features"]).all()
        and np.all(v["diagnostics"][:, 0] == 1),
        "VMD convergence",
    )
    return a, indices, y, np.column_stack((h.real, h.imag)), v
