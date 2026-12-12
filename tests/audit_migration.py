"""One-time migration audit. This also checks all archived source and result files."""
from pathlib import Path
import hashlib, json
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "archive/pre_layout_20261212"
OLD = SNAP / "research"


def audit():
    manifest = json.loads((SNAP / "manifest.json").read_text(encoding="utf8"))
    for f, sha in manifest.items():
        assert hashlib.sha256((OLD / f).read_bytes()).hexdigest() == sha, f
    print("SHA256", len(manifest))

    def checkmat(src, dst, keys):
        old, new = [loadmat(p, squeeze_me=True, variable_names=keys) for p in (src, dst)]
        for k in keys:
            np.testing.assert_array_equal(old[k], new[k], err_msg=f"{src} {k}")

    for sub in [
        "results_healthy_v2_regression_30",
        "results_healthy_v2_regression_30_32sym",
        "results_healthy_v2_regression_600_32sym",
    ]:
        before = OLD / "03_ofdm_estimation" / sub
        after = ROOT / "datasets/healthy" / ("v2_600_32sym" if "_600_" in sub else sub)
        checkmat(
            before / "observations.mat",
            after / "observations.mat",
            ["freq_hz", "H_est", "H_est_db"],
        )
        checkmat(before / "labels.mat", after / "labels.mat", ["Z_in"])
        for name in ["samples.csv", "split.json"]:
            assert (before / name).read_bytes() == (after / name).read_bytes(), (sub, name)
        print(sub, "OK")
    checkmat(
        OLD / "05_impedance_regression/results_v1/vmd.mat",
        ROOT / "datasets/processed/vmd.mat",
        ["features", "diagnostics"],
    )
    for s in range(0, 31, 5):
        f = f"data_{s:02d}.mat"
        checkmat(
            OLD / "07_snr/results_v1" / f,
            ROOT / "datasets/processed/snr" / f,
            ["sample_id", "freq_hz", "H", "features", "diagV", "measured"],
        )
    print("7 SNR match")
    for before, after in [
        ("01_cable_parameters/results", "cable_parameters"),
        ("02_channel_model/results", "channel_model"),
        ("03_ofdm_estimation", "ofdm"),
    ]:
        for f in (OLD / before).rglob("*.csv"):
            rel = f.relative_to(OLD / before)
            if (
                "healthy_v2_regression" in str(rel)
                or "timing" in str(rel)
                or "layered_v1" in str(rel)
            ):
                continue
            now = ROOT / "results/matlab" / after / rel
            if not now.exists():
                raise ValueError(now)
            if rel.parts[0] == "results_rlgc":
                a, b = [
                    np.genfromtxt(p, delimiter=",", names=True, dtype=None, encoding="utf8")
                    for p in (f, now)
                ]
                assert a.dtype.names == b.dtype.names and a.shape == b.shape
                for k in a.dtype.names:
                    if a[k].dtype.kind == "f":
                        np.testing.assert_allclose(a[k], b[k], atol=1e-14, rtol=0, err_msg=k)
                    else:
                        np.testing.assert_array_equal(a[k], b[k])
                print("Teaching model CSV within 1e-14", rel)
                continue
            assert now.read_bytes() == f.read_bytes(), rel
            print("CSV match", rel)


if __name__ == "__main__":
    audit()
