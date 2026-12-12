import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import paths
import numpy as np
from fusion import ex, OUT
from src.visualization import comparison as report

ROOT = Path(__file__).resolve().parent


def verify():
    a, tr, va, te, y, h, db, v = ex.data()
    checks = []
    for level in ["mix"] + list(map(str, ex.S)):
        units = ex.S if level == "mix" else [int(level)]
        tests = ex.S if level in ["mix", "20"] else units
        idx = lambda ids, ss: np.concatenate([ids + 600 * ex.S.index(s) for s in ss])
        ti, qi = idx(tr, units), idx(te, tests)
        # Reassemble block distances independently from the phase 09 inputs.
        old, _ = ex.features(h, db, v, ti)
        stat = old["E"][:, 1856:] * np.sqrt(2)
        pc = old["db"]
        for key, x in [
            ("full", np.c_[old["A"] / np.sqrt(2), stat / 2, pc / 2]),
            ("short", np.c_[stat, pc] / np.sqrt(2)),
        ]:
            with np.load(OUT / f"{level}_{key}.npz") as d:
                w, lam = float(d["width"]), float(d["lam"])
                k = ex.base.kernel(x, ti, ti, w)
                q = ex.base.kernel(x, ti, qi, w)
                direct = ex.base.predict(k, q, np.tile(y[tr], (len(units), 1)), lam)
                diff = np.max(abs(direct - d["pred"].reshape(len(qi), -1)))
                assert diff < 1e-6
                checks.append(dict(level=level, model=key, max_diff=diff))
                print(level, key, diff, flush=True)
    ex.save(OUT / "checks.csv", checks)


def build():
    payload = report.collect(ex.KEYS + ["full", "short"], OUT)
    if (ROOT / "template.html").is_file():
        report.report(
            payload,
            ROOT,
            paths.HTML / "統計與PCA特徵融合.html",
            [
                ("特徵融合（Feature Fusion）", "將不同方式取得的特徵合併，讓同一個回歸模型共同使用。本次比較保留與移除原始通道兩種版本。"),
                ("區塊權重", "不同類型的特徵各自標準化後再縮放。權重指它們在平方距離公式中的係數，並非對最終預測的貢獻百分比。"),
            ],
        )


if __name__ == "__main__":
    import sys

    if "verify" in sys.argv:
        verify()
    else:
        build()
