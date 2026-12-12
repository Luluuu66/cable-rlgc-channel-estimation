from src.utils import paths

"""Validate the training grid and spectra, then aggregate at the family level."""
from src.training.mixed import OUT, ROOT, KEYS, S, base, save, np, csv, data, features
import json, sys
from html import escape


def read(file):
    with file.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def check_mix():
    a, tr, va, te, y, h, db, v = data()
    ti = np.concatenate([tr + 600 * j for j in range(7)])
    query = np.concatenate([te + 600 * j for j in range(7)])
    xs, _ = features(h, db, v, ti)
    checks = []
    for key, x in xs.items():
        with np.load(OUT / f"mix_{key}.npz") as d:
            w, lam = float(d["width"]), float(d["lam"])
            k = base.kernel(x, ti, ti, w)
            q = base.kernel(x, ti, query, w)
            direct = base.predict(k, q, np.tile(y[tr], (7, 1)), lam)
            diff = abs(direct - d["pred"].reshape(630, -1)).max()
            assert diff < 1e-6
            checks.append(dict(model=key, max_abs_error=diff))
            print(key, diff, flush=True)
    save("check_mix.csv", checks)


def collect(keys=KEYS, out=OUT):
    a, (_, _, te), y, _, _ = base.load()
    old = read(paths.result("03_snr") / "metrics.csv")
    family = a["family_id"][te]
    ids = np.unique(family)
    ix = np.array([np.where(family == g)[0] for g in ids])
    assert ix.shape == (45, 2)
    rows, summary, detail = [], [], []
    fm = {}
    for mode in ["matched", "fixed20", "mix"]:
        for key in keys:
            source = OUT if key in KEYS else out
            errors = []
            for s in S:
                level = {"matched": str(s), "fixed20": "20", "mix": "mix"}[mode]
                name = level + "_" + key
                cand = read(source / (name + "_grid.csv"))
                assert len({(r["width"], r["lam"]) for r in cand}) == 77
                best = min(cand, key=lambda r: float(r["validation_rmse"]))
                with np.load(source / (name + ".npz")) as d:
                    np.testing.assert_array_equal(d["sample"], a["sample_id"][te])
                    assert all(float(d[k]) == float(best[k]) for k in best)
                    (j,) = np.flatnonzero(d["snrs"] == s)
                    p = d["pred"][j]
                stats = base.metrics(y[te], p)
                if mode != "mix" and key in ["A", "D", "E"]:
                    (r,) = [
                        r
                        for r in old
                        if r["mode"] == mode and r["model"] == key and int(r["snr"]) == s
                    ]
                    np.testing.assert_allclose(
                        stats["rmse_ohm"], float(r["rmse_ohm"]), atol=1e-7, rtol=0
                    )
                rows.append(dict(mode=mode, model=key, snr=s, **stats, **best))
                e = (abs(p - y[te]) ** 2).mean(1)
                errors.append(e[ix].mean(1))
                for i, idx in enumerate(te):
                    detail.append(
                        dict(
                            mode=mode,
                            model=key,
                            snr=s,
                            sample=int(a["sample_id"][idx]),
                            family=int(family[i]),
                            rmse=np.sqrt(e[i]),
                        )
                    )
            fm[mode + "_" + key] = np.array(errors)
            rmse = np.sqrt(np.mean(errors, axis=1))
            summary.append(
                dict(
                    mode=mode,
                    model=key,
                    pooled=np.sqrt(np.mean(errors)),
                    worst=rmse.max(),
                    worst_snr=S[rmse.argmax()],
                )
            )
    assert len(rows) == 21 * len(keys) and len(detail) == 90 * len(rows)
    save(out / "metrics.csv", rows)
    save(out / "summary.csv", summary)
    save(out / "per_sample.csv", detail)
    draws = np.random.default_rng(42).integers(0, 45, (10000, 45))
    pairs = []
    for ref in fm:
        for target in fm:
            if ref == target:
                continue
            if (
                ref.split("_")[0] != target.split("_")[0]
                and ref.split("_", 1)[1] != target.split("_", 1)[1]
            ):
                continue
            u, t = fm[ref].mean(0), fm[target].mean(0)
            effect = 100 * (1 - np.sqrt(t[draws].mean(1) / u[draws].mean(1)))
            lo, hi = np.percentile(effect, [2.5, 97.5])
            pairs.append(
                dict(
                    ref=ref,
                    target=target,
                    won=int((t < u).sum()),
                    pct=100 * (1 - np.sqrt(t.mean() / u.mean())),
                    lo=lo,
                    hi=hi,
                )
            )
    save(out / "paired.csv", pairs)
    print(sorted([(round(r["pooled"], 4), r["mode"], r["model"]) for r in summary]))
    print(
        [
            r
            for r in pairs
            if r["target"] == "mix_E"
            and r["ref"] in ["fixed20_E", "matched_E", "mix_H_db", "mix_D"]
        ]
    )
    var = {l: read(OUT / f"{l}_variance.csv")[0] for l in ["mix"] + list(map(str, S))}
    return [rows, summary, pairs, var]


def report(payload, root=ROOT, target=paths.HTML / "PCA與混合SNR完整比較.html", extra_terms=()):
    terms = [
        ("主成分分析（PCA）", "Principal Component Analysis。從訓練資料找出變化最大的方向，將每筆資料投影到這些方向。找方向時不使用阻抗標籤。"),
        ("解釋變異比", "保留的主成分所涵蓋的輸入變異占比。它描述輸入資料，不代表阻抗預測的準確率。"),
        ("八維特徵與標準化", "為對齊 VMD 和分頻段統計，PCA 也固定取前八個方向。先減去訓練平均再做 PCA，投影分數逐欄標準化，因此八個方向在距離中等權。"),
        ("混合 SNR", "七個訊噪比的訓練資料等量合併，只訓練一個模型。測試時不需要輸入 SNR。"),
        ("分頻段統計", "把通道對數幅值切為四個等寬頻段，每段 232 點，取平均及標準差，得到八個數值。"),
        ("合併 RMSE", "七種強度等權，把全部誤差平方後一起平均再開根號，等於七個 RMSE 的平方平均開根號。"),
        ("最差 RMSE", "七種訊噪比中最高的 RMSE，用於檢查模型在哪種環境退步最多。"),
    ]
    for line in (paths.TERMS).read_text(encoding="utf-8-sig").splitlines():
        if line and not line.startswith(
            ("#", "RMSE ·", "中位數", "MATLAB", "懲罰因子", "平均阻抗基準", "Ridge")
        ):
            terms.append(line.replace("|Z|", "∣Z∣").split("|", 1))
    glossary = "".join(
        f"<div><b>{escape(t)}</b><br>{escape(d)}</div>" for t, d in [*extra_terms, *terms]
    )
    page = (root / "template.html").read_text(encoding="utf-8-sig")
    target.write_text(
        page.replace("<!--terms-->", glossary).replace(
            "/*data*/null", json.dumps(payload, allow_nan=False)
        ),
        encoding="utf8",
    )
