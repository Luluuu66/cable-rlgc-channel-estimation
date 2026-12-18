"""Recheck stored forecasts, aggregate using all complex bins and resample families."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import paths
from prepare import OUT, ROOT, ex, KEYS, np
import csv, json
from html import escape

MODELS = ["RF", "XGB", "LGB", "LS128", "LS"]


def saved_metrics():
    with (ex.OUT / "metrics.csv").open(encoding="utf8") as f:
        return {
            (r["model"], int(r["snr"])): float(r["rmse_ohm"])
            for r in csv.DictReader(f)
            if r["mode"] == "mix"
        }


def collect():
    old = saved_metrics()
    a, (_, va, te), y, _, _ = ex.base.load()
    d = np.load(OUT / "targets.npz")
    b = d["basis"]
    np.testing.assert_array_equal(d["sample"], a["sample_id"][te])
    np.testing.assert_allclose(d["test"], np.c_[y[te].real, y[te].imag])
    fam = d["family"]
    ix = np.array([np.flatnonzero(fam == g) for g in np.unique(fam)])
    assert ix.shape == (45, 2)

    def proj(z):
        real = np.concatenate([z.real, z.imag], axis=-1)
        restore = ((real - d["mean"]) @ b.T) @ b + d["mean"]
        return restore[..., :928] + 1j * restore[..., 928:]

    floor = ex.base.metrics(y[te], proj(y[te]))["rmse_ohm"]
    scores, summary, detail, validation = [], [], [], []
    byfamily = {}
    for key in KEYS:
        with np.load(ex.OUT / ("mix_" + key + ".npz")) as prev:
            np.testing.assert_array_equal(prev["sample"], d["sample"])
            forecasts = {"LS": prev["pred"], "LS128": proj(prev["pred"])}
        for model in MODELS[:3]:
            with np.load(OUT / f"{model}_{key}.npz") as r:
                np.testing.assert_array_equal(r["sample"], d["sample"])
                search = json.loads(str(r["search"]))
                j = int(np.argmin([v["rmse"] for v in search]))
                assert j == r["selected"]
                np.testing.assert_array_equal(r["best"], search[j]["rounds"])
                restored = (r["scores"] * d["sd"]) @ b + d["mean"]
                np.testing.assert_allclose(
                    np.sqrt(
                        ((restored[:630] - np.tile(d["val"], (7, 1))) ** 2).sum(1).mean() / 928
                    ),
                    search[j]["rmse"],
                )
                forecasts[model] = r["pred"]
                np.testing.assert_allclose(
                    restored[630:],
                    np.concatenate([r["pred"].real, r["pred"].imag], axis=2).reshape(630, -1),
                    atol=1e-9,
                )
                for i, item in enumerate(search):
                    params = item["params"]
                    rounds = item["rounds"]
                    validation.append(dict(
                        model=model, key=key, depth=params["max_depth"],
                        rate=params.get("eta", params.get("learning_rate", "")),
                        leaf=params.get("min_samples_leaf", ""),
                        low=min(rounds), high=max(rounds), median=float(np.median(rounds)),
                        rmse=item["rmse"], selected=i == j,
                    ))
        for model, p in forecasts.items():
            assert p.shape == (7, 90, 928) and np.isfinite(p).all()
            e = abs(p - y[te])
            mse = (e ** 2).mean(2)
            byfamily[model + "_" + key] = mse.mean(0)[ix].mean(1)
            rms = np.sqrt(mse.mean(1))
            for i, s in enumerate(ex.S):
                stats = ex.base.metrics(y[te], p[i])
                np.testing.assert_allclose(rms[i], stats["rmse_ohm"])
                if model == "LS":
                    np.testing.assert_allclose(rms[i], old[key, s], atol=1e-8)
                scores.append(dict(model=model, key=key, snr=s, **stats))
                for j, sample in enumerate(d["sample"]):
                    detail.append(
                        dict(
                            model=model,
                            key=key,
                            snr=s,
                            sample=int(sample),
                            family=int(fam[j]),
                            rmse=np.sqrt(mse[i, j]),
                        )
                    )
            summary.append(
                dict(
                    model=model,
                    key=key,
                    rmse=np.sqrt(mse.mean()),
                    mae=e.mean(),
                    nmse_db=10 * np.log10(mse.mean() / (abs(y[te]) ** 2).mean()),
                    worst=rms.max(),
                    snr=ex.S[rms.argmax()],
                )
            )
    pairs = []
    draw = np.random.default_rng(paths.config("training")["seed"]).integers(
        0, 45, (paths.config("training")["resamples"], 45)
    )
    values = {k: v[draw].mean(1) for k, v in byfamily.items()}
    for ref, u in byfamily.items():
        for tgt, t in byfamily.items():
            if ref == tgt:
                continue
            lo, hi = np.percentile(100 * (1 - np.sqrt(values[tgt] / values[ref])), [2.5, 97.5])
            ties = np.isclose(t, u, rtol=1e-12, atol=1e-12)
            pairs.append(
                dict(
                    ref=ref,
                    tgt=tgt,
                    pct=100 * (1 - np.sqrt(t.mean() / u.mean())),
                    won=int(((t < u) & ~ties).sum()),
                    ties=int(ties.sum()),
                    lo=lo,
                    hi=hi,
                )
            )
    for name, rows in [
        ("summary", summary),
        ("metrics", scores),
        ("per_sample", detail),
        ("paired", pairs),
        ("validation", validation),
    ]:
        ex.save(OUT / (name + ".csv"), rows)
    print("Projection floor", floor)
    for r in summary:
        print(r["key"], r["model"], round(r["rmse"], 4))
    family_data = [
        dict(id=int(g), **{k: float(np.sqrt(m[i])) for k, m in byfamily.items()})
        for i, g in enumerate(np.unique(fam))
    ]
    ex.save(OUT / "family_rmse.csv", family_data)
    return [summary, scores, pairs, validation, floor, family_data]


if __name__ == "__main__":
    payload = collect()
    (OUT / "report_data.json").write_text(json.dumps(payload, allow_nan=False), encoding="utf8")
