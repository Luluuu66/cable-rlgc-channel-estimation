"""Six input designs using the shared LS-SVM implementation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import paths
import csv
import numpy as np

ROOT = Path(__file__).resolve().parent
from src.training import regression as base

OUT = paths.result("02_ablation")


def save(name, rows):
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


from src.features.statistical import designs


def main():
    obs, (tr, va, te), y, raw, v = base.load()
    xs = designs(obs, raw, v["features"], tr)
    OUT.mkdir(exist_ok=True)
    grid, selected = [], {}
    for key, x in xs.items():
        print("tuning", key, flush=True)
        for width in base.WIDTHS:
            k = base.kernel(x, tr, tr, width)
            q = base.kernel(x, tr, va, width)
            for lam in base.LAMBDAS:
                pred = base.predict(k, q, y[tr], lam)
                grid.append(dict(model=key, width=width, lam=lam, **base.metrics(y[va], pred)))
        selected[key] = min((r for r in grid if r["model"] == key), key=lambda r: r["rmse_ohm"])
    save("validation_grid.csv", grid)
    summary, samples = [], []
    for split, ids in [("validation", va), ("test", te)]:
        pred = {}
        for key, x in xs.items():
            w, lam = selected[key]["width"], selected[key]["lam"]
            z = base.predict(base.kernel(x, tr, tr, w), base.kernel(x, tr, ids, w), y[tr], lam)
            pred[key] = z
            summary.append(
                dict(
                    split=split,
                    model=key,
                    dim=x.shape[1],
                    width=w,
                    lam=lam,
                    **base.metrics(y[ids], z)
                )
            )
            for j, i in enumerate(ids):
                samples.append(
                    dict(
                        split=split,
                        model=key,
                        sample=int(obs["sample_id"][i]),
                        family=int(obs["family_id"][i]),
                        **base.metrics(y[i], z[j])
                    )
                )
        with np.load(paths.result("01_baseline") / (split + ".npz")) as old:
            np.testing.assert_array_equal(old["sample_id"], obs["sample_id"][ids])
            for key, ref in [("A", "lssvm"), ("D", "vmd_lssvm")]:
                np.testing.assert_allclose(pred[key], old[ref], rtol=0, atol=1e-8)
        np.savez_compressed(
            OUT / (split + ".npz"),
            sample_id=obs["sample_id"][ids],
            family=obs["family_id"][ids],
            freq_hz=obs["freq_hz"],
            truth=y[ids],
            **pred
        )
    save("metrics.csv", summary)
    save("per_sample.csv", samples)
    print((OUT / "metrics.csv").read_text())


if __name__ == "__main__":
    main()
