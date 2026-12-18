"""Run with python -B -m unittest discover -s tests."""
from pathlib import Path
import csv
import json
import unittest
import numpy as np
from scipy.io import loadmat
from src.data.data_loader import load
from src.data.preprocessing import normalize
from src.evaluation.metrics import metrics
from src.features.statistical import band_stats
from src.models.classical.lssvm import kernel, predict
from src.utils.paths import ROOT, HTML, HEALTHY, PROCESSED, DATASET


class Unit(unittest.TestCase):
    def test_scale_training_only(self):
        z = normalize(np.array([[1.0], [3.0], [101.0]]), [0, 1])
        np.testing.assert_allclose(z[:, 0], [-1, 1, 99])

    def test_bands(self):
        z = np.repeat(np.arange(4.0), 232)[None, :]
        np.testing.assert_array_equal(band_stats(z), [[0, 1, 2, 3, 0, 0, 0, 0]])

    def test_complex_error(self):
        r = metrics(np.array([5j]), np.array([3 + 9j]))
        self.assertEqual((r["rmse_ohm"], r["mae_ohm"], r["nmse_db"]), (5, 5, 0))

    def test_intercept(self):
        x = np.arange(4.0)[:, None]
        for w in [None, 1.0]:
            z = predict(
                kernel(x, [0, 1, 2], [0, 1, 2], w),
                kernel(x, [0, 1, 2], [3], w),
                np.full((3, 2), 3 + 4j),
                0.1,
            )
            np.testing.assert_allclose(z, 3 + 4j)


class Regression(unittest.TestCase):
    def test_matlab(self):
        a, parts, y, _, _ = load()
        self.assertEqual(y.shape, (600, 928))
        self.assertEqual([len(set(a["family_id"][i])) for i in parts], [210, 45, 45])
        self.assertTrue(json.loads((HEALTHY / "validation.json").read_text())["all_checks_pass"])
        for s in DATASET["snr_db"]:
            f = loadmat(PROCESSED / f"snr/data_{s:02d}.mat", squeeze_me=True)
            self.assertEqual(s, f["snr"])
            np.testing.assert_array_equal(f["sample_id"], a["sample_id"])
            np.testing.assert_array_equal(f["freq_hz"], a["freq_hz"])
            self.assertTrue((f["diagV"][:, 0] == 1).all())
            if s == 20:
                np.testing.assert_allclose(f["H"], a["H_est"], rtol=0, atol=1e-12)

    def test_noise(self):
        folder = PROCESSED / "snr"
        truth = loadmat(folder / "noise_audit.mat")["H_reference"]
        streams, seeds = [], []
        for snr in DATASET["snr_db"]:
            f = loadmat(folder / f"data_{snr:02d}.mat", squeeze_me=True)
            seeds.extend(f["noise_seed"])
            self.assertLess(np.max(abs(f["measured"] - snr)), 0.1)
            residual = f["H"] - truth
            residual /= np.linalg.norm(residual, axis=0)
            for previous in streams:
                similarity = abs((previous.conj() * residual).sum(axis=0))
                self.assertLess(similarity.max(), 1 - 1e-10)
            streams.append(residual)
        self.assertEqual(len(set(seeds)), 4200)

    def test_search(self):
        from src.utils.paths import config
        cfg = config("training")
        for model in ("XGB", "LGB", "RF"):
            for key in config("features")["tree_inputs"]:
                with np.load(ROOT / "results/06_model_comparison" / f"{model}_{key}.npz") as d:
                    rows = json.loads(str(d["search"]))
                    self.assertEqual(len(rows), 4 * (len(cfg["forest_rounds"]) if model == "RF" else 1))
                    self.assertEqual(int(d["selected"]), np.argmin([r["rmse"] for r in rows]))
                    if model != "RF":
                        curves = json.loads(str(d["history"]))
                        self.assertEqual(len(curves), 128)
                        np.testing.assert_array_equal(d["best"], [np.argmin(c)+1 for c in curves])
                        self.assertTrue(all(len(c) <= cfg["max_rounds"] for c in curves))

    def test_tables(self):
        def rows(f):
            with f.open(encoding="utf-8-sig") as fp:
                return list(csv.DictReader(fp))

        def key(r):
            return tuple(r.get(k, "") for k in ["split", "mode", "snr", "model", "key"])

        def values(r):
            return [float(r[k]) for k in ["rmse_ohm", "mae_ohm", "nmse_db"]]

        ref = rows(ROOT / "tests/reference_metrics.csv")
        for stage in sorted(set(r["stage"] for r in ref)):
            with self.subTest(stage=stage):
                raw = rows(ROOT / "results" / stage / "metrics.csv")
                actual = {key(r): values(r) for r in raw}
                expected = {key(r): values(r) for r in ref if r["stage"] == stage}
                self.assertEqual(len(actual), len(raw))
                self.assertEqual(actual.keys(), expected.keys())
                err = np.abs(np.array([actual[k] for k in expected]) - list(expected.values()))
                print(stage, len(raw), "max abs diff:", err.max(axis=0))
                np.testing.assert_allclose(err, 0, atol=1e-6, rtol=0)

    def test_mixed(self):
        with (ROOT / "results/03_snr/mixed/summary.csv").open(encoding="utf8") as f:
            (row,) = [r for r in csv.DictReader(f) if r["mode"] == "mix" and r["model"] == "E"]
        self.assertAlmostEqual(float(row["pooled"]), 2.698368813865215, places=6)

    def test_phase2_report(self):
        import base64
        import re

        page = (HTML / "phase2.html").read_text(encoding="utf8")
        images = re.findall(r'data:image/png;base64,([^"]+)', page)
        self.assertEqual(len(images), 5)
        for name, raw in zip(("models", "snr", "sample", "rounds", "noise"), images):
            png = ROOT / "reports/figures/phase2" / (name + ".png")
            self.assertEqual(base64.b64decode(raw, validate=True), png.read_bytes())
        self.assertIn("phase2.html", (HTML / "index.html").read_text(encoding="utf8"))

    def test_reports(self):
        for title in ["阻抗回歸實驗報告", "VMD消融實驗", "SNR抗雜訊實驗", "PCA與混合SNR完整比較", "統計與PCA特徵融合", "傳統機器學習比較"]:
            page = (HTML / (title + ".html")).read_text(encoding="utf8")
            self.assertIn("RMSE", page)
            self.assertNotIn("/*data*/null", page.lower())
            self.assertNotIn("<!--terms-->", page)
