"""Read-only audit of locally generated healthy v2 frequency grids. No training."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat, whosmat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import frequency as grid

DATA = ROOT / "datasets"
PROCESSED = DATA / "processed"
RESULTS = ROOT / "results"
MATLAB = RESULTS / "matlab"
CONFIG = json.loads((ROOT / "configs/dataset.yaml").read_text(encoding="utf8"))


def check_spectrum(path, shapes, check=None):
    """Read headers and frequency coordinates without loading spectra."""
    dims = {key: size for key, size, _ in whosmat(path)}
    for key, shape in shapes.items():
        if dims.get(key) != shape:
            raise ValueError(f"{path} {key}: expected {shape}, got {dims.get(key)}")
    fields = ["freq_hz", "bin_zero_based", "rows", "f"]
    data = loadmat(path, variable_names=fields, squeeze_me=True)
    try:
        if check is not None:
            check(data)
        else:
            grid.require_axis(data["freq_hz"], grid.OUTPUT_HZ, "freq_hz")
    except (KeyError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def check_physics():
    rel = Path("health_v1_v2/v2_rlgc.csv")
    current = MATLAB / "cable_parameters" / rel
    reference = DATA / "reference/01_cable_parameters/results" / rel
    sweep = np.loadtxt(current, delimiter=",", skiprows=1)
    grid.require_axis(sweep[:, 0], grid.SWEEP_HZ, str(current))
    grid.require_axis(sweep[::25, 0], grid.PILOT_HZ, "sweep to pilots")
    if reference.exists():
        saved = np.loadtxt(reference, delimiter=",", skiprows=1)
        grid.require_axis(saved[:, 0], grid.SWEEP_HZ, str(reference))
        np.testing.assert_array_equal(sweep[:, 1:], saved[:, 1:])
        print("Current and reference v2 RLGC tables agree.")
    pilots = MATLAB / "ofdm/results_layered_v2/example_A_subcarriers.csv"
    bins, hz = np.loadtxt(pilots, delimiter=",", skiprows=1, usecols=(0, 1)).T
    grid.require_axis(bins, grid.PILOT_BINS, "OFDM bin")
    grid.require_axis(hz, grid.PILOT_HZ, "OFDM Hz")
    grid.require_axis(hz[grid.OUTPUT_ROWS], grid.OUTPUT_HZ, "export Hz")
    print(f"RLGC {len(sweep)} -> OFDM {len(hz)} -> paired H/Z {len(grid.OUTPUT_HZ)}")


def check_vmd():
    paths = [PROCESSED / "vmd.mat"]
    paths.extend(PROCESSED / f"snr/data_{snr:02d}.mat" for snr in CONFIG["snr_db"])
    paths.extend((RESULTS / "14_fair_comparison").glob("vmd_??.mat"))
    paths.extend(p for p in (MATLAB / "vmd/case_a_vmd.mat", PROCESSED / "length_pilot.mat",
                             RESULTS / "15_band_mechanism/data.mat") if p.is_file())
    for path in paths:
        data = loadmat(path, variable_names=["settings"], simplify_cells=True)
        if data["settings"]["NumIMFs"] != 4:
            raise ValueError(f"{path}: expected 4 VMD modes for healthy v2")
    print(f"VMD: {len(paths)} settings checked, 4 modes each")


def main():
    check_physics()
    base = DATA / CONFIG["healthy"]
    grid.check_metadata(json.loads((base / "validation.json").read_text(encoding="utf8")))
    nfreq = grid.OUTPUT_HZ.size
    check_spectrum(base / "observations.mat", dict.fromkeys(("H_est", "H_est_db"), (nfreq, 600)),
                   grid.check_observation_grid)
    folders = {base}
    for folder in (DATA / "healthy").glob("v2_*_32sym"):
        if folder.is_dir() and folder.name.split("_")[1].isdigit():
            folders.add(folder)
    for folder in sorted(folders, key=lambda p: int(p.name.split("_")[1])):
        size = int(folder.name.split("_")[1])
        shape = (nfreq, size)
        check_spectrum(folder / "labels.mat", {"Z_in": shape},
                       grid.check_observation_grid if folder == base else None)
        source = PROCESSED / "snr" if folder == base else folder
        for snr in CONFIG["snr_db"]:
            check_spectrum(source / f"data_{snr:02d}.mat", {"H": shape})
        print(f"{folder.name}: labels and {len(CONFIG['snr_db'])} SNR files OK")
    cases = PROCESSED / "generalization"
    if cases.is_dir():
        for case in ("control", "short", "long", "low", "high", "RC", "RL"):
            path = cases / f"{case}.mat"
            check_spectrum(path, {"H": (nfreq, 90, len(CONFIG["snr_db"])), "Z": (nfreq, 90)},
                           grid.check_generalization_grid)
        print("Generalization: 7 complete pilot grids and selections OK")
    for path in (PROCESSED / "length_pilot.mat", RESULTS / "15_band_mechanism/data.mat"):
        if path.exists():
            check_spectrum(path, dict.fromkeys(("H", "Z"), (nfreq, 690)))
            print(f"{path.name}: paired spectra OK")
    check_vmd()
    checked = 0
    for folder in sorted(RESULTS.glob("0[1-6]_*")):
        for path in folder.glob("*.npz"):
            with np.load(path) as result:
                for key in ("freq_hz", "freq"):
                    if key in result.files:
                        grid.require_axis(result[key], grid.OUTPUT_HZ, str(path))
                        checked += 1
    print(f"01-06: {checked} saved frequency axes OK (only files with an axis).")


if __name__ == "__main__":
    main()
