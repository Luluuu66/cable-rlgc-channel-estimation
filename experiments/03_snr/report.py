"""Audit saved test data and produce the standalone report."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import paths
from run_snr import OUT, ROOT, base, LEVELS, KEYS, write, np, csv
import json
from html import escape


def rows(name):
    with (OUT / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def main():
    a, (_, _, te), y, _, _ = base.load()
    metrics = rows("metrics.csv")
    grid = rows("validation_grid.csv")
    diagnostics = rows("diagnostics.csv")
    assert len(grid) == 1617 and len(metrics) == 42 and len(diagnostics) == 7
    pairs, records = [], []
    draws = np.random.default_rng(paths.config("training")["seed"]).integers(
        0, 45, (paths.config("training")["resamples"], 45)
    )
    for snr in sorted(LEVELS):
        with np.load(OUT / f"test_{snr:02d}.npz") as d:
            np.testing.assert_array_equal(d["sample_id"], a["sample_id"][te])
            np.testing.assert_array_equal(d["truth"], y[te])
            groups = np.unique(d["family"])
            ix = np.array([np.flatnonzero(d["family"] == g) for g in groups])
            assert ix.shape == (45, 2)
            for mode in ["matched", "fixed20"]:
                errs = {}
                for k in KEYS:
                    pred = d[mode + "_" + k]
                    e = np.abs(pred - y[te])
                    assert np.isfinite(e).all()
                    errs[k] = (e ** 2).mean(1)[ix].mean(1)
                    (row,) = [
                        r
                        for r in metrics
                        if int(r["snr"]) == snr and r["mode"] == mode and r["model"] == k
                    ]
                    train = snr if mode == "matched" else 20
                    choices = [r for r in grid if int(r["snr"]) == train and r["model"] == k]
                    assert len({(r["width"], r["lam"]) for r in choices}) == 77
                    best = min(choices, key=lambda r: float(r["rmse_ohm"]))
                    assert all(best[k] == row[k] for k in ["lam", "width"])
                    np.testing.assert_allclose(
                        [
                            np.sqrt(errs[k].mean()),
                            e.mean(),
                            10 * np.log10((e ** 2).sum() / (abs(y[te]) ** 2).sum()),
                        ],
                        [float(row[j]) for j in ("rmse_ohm", "mae_ohm", "nmse_db")],
                        rtol=1e-10,
                    )
                    for i, idx in enumerate(te):
                        records.append(
                            dict(
                                snr=snr,
                                mode=mode,
                                model=k,
                                sample=int(a["sample_id"][idx]),
                                family=int(a["family_id"][idx]),
                                rmse_ohm=np.sqrt(np.mean(e[i] ** 2)),
                            )
                        )
                for ref, key in [("A", "D"), ("A", "E"), ("D", "E")]:
                    u, v = errs[ref], errs[key]
                    delta = 100 * (1 - np.sqrt(v[draws].mean(1) / u[draws].mean(1)))
                    lo, hi = np.percentile(delta, [2.5, 97.5])
                    pairs.append(
                        dict(
                            snr=snr,
                            mode=mode,
                            ref=ref,
                            key=key,
                            won=int((v < u).sum()),
                            pct=100 * (1 - np.sqrt(v.mean() / u.mean())),
                            low=lo,
                            high=hi,
                        )
                    )
    write("paired.csv", pairs)
    write("per_sample.csv", records)
    terms = [
        ("同條件訓練（matched）", "在每個訊噪比各自訓練、驗證與測試。用來觀察事先知道雜訊強度並有相應資料時的表現。"),
        ("固定 20 dB 訓練（fixed20）", "只用 20 dB 訓練和選參，連標準化尺度也固定。把同一模型放到不同雜訊強度，評估跨訊噪比泛化。"),
        ("加性白高斯雜訊（AWGN）", "本實驗加在接收訊號上的隨機雜訊，各時間點獨立、服從常態分布。沒有模擬突發的脈衝雜訊。"),
        ("分頻段統計", "將通道對數幅值分為四個等寬頻段，每段 232 點。平均值表示強弱，標準差描述段內起伏，合計八個特徵。"),
        ("殘差比", "原始對數幅值曲線扣除四個模態後的剩餘量，以其二範數除以原曲線二範數。它反映分解未涵蓋的成分，不能直接解讀成去除的雜訊比例。"),
        ("配對比較", "在相同測試家族比較兩個模型。降幅為正代表候選模型較好，95% 區間跨過零時，改善方向仍不確定。"),
    ]
    for line in (paths.TERMS).read_text(encoding="utf-8-sig").splitlines():
        if (
            line
            and not line.startswith("#")
            and not line.startswith(("RMSE ·", "RMSE 降幅", "SNR ·", "中位數"))
        ):
            terms.append(line.replace("|Z|", "∣Z∣").split("|", 1))
    terms.append(("中位數", "將數值排序後取中間的值。若有偶數筆，取最中間兩個值的平均。"))
    glossary = "".join(f"<div><b>{escape(t)}</b><br>{escape(d)}</div>" for t, d in terms)
    page = (ROOT / "template.html").read_text(encoding="utf-8-sig")
    (paths.HTML / "SNR抗雜訊實驗.html").write_text(
        page.replace("<!--terms-->", glossary).replace(
            "/*data*/null", json.dumps([metrics, pairs, diagnostics], allow_nan=False)
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
