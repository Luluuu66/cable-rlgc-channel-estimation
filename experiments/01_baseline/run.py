import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import paths
import csv
import numpy as np
from src.training.regression import load, normalize, kernel, predict, metrics, LAMBDAS, WIDTHS

OUT = paths.result("01_baseline")


def write(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    a, (tr, va, te), y, x, v = load()
    raw = normalize(x, tr)
    augmented = np.column_stack((raw, normalize(v["features"], tr))) / np.sqrt(2)
    designs = {"ridge": raw, "lssvm": raw, "vmd_lssvm": augmented}
    grid, best = [], {}
    for name, features in designs.items():
        candidates = []
        for width in [None] if name == "ridge" else WIDTHS:
            k = kernel(features, tr, tr, width)
            q = kernel(features, tr, va, width)
            for lam in LAMBDAS:
                p = predict(k, q, y[tr], lam)
                candidates.append(dict(model=name, width=width, lam=lam, **metrics(y[va], p)))
        grid.extend(candidates)
        best[name] = min(candidates, key=lambda r: r["rmse_ohm"])
    write("validation_grid.csv", grid)
    summary, records = [], []
    for split, ids in [("validation", va), ("test", te)]:
        preds = {"mean": np.broadcast_to(y[tr].mean(axis=0), y[ids].shape)}
        for name, features in designs.items():
            width = best[name]["width"]
            preds[name] = predict(
                kernel(features, tr, tr, width),
                kernel(features, tr, ids, width),
                y[tr],
                best[name]["lam"],
            )
        for name, p in preds.items():
            summary.append(
                dict(
                    split=split,
                    model=name,
                    width=best.get(name, {}).get("width"),
                    lam=best.get(name, {}).get("lam"),
                    **metrics(y[ids], p)
                )
            )
            for j, i in enumerate(ids):
                records.append(
                    dict(
                        split=split,
                        model=name,
                        sample=int(a["sample_id"][i]),
                        family=int(a["family_id"][i]),
                        **metrics(y[i], p[j])
                    )
                )
        np.savez_compressed(
            OUT / (split + ".npz"),
            sample_id=a["sample_id"][ids],
            freq_hz=a["freq_hz"],
            truth=y[ids],
            **preds
        )
    write("metrics.csv", summary)
    write("per_sample.csv", records)
    print((OUT / "metrics.csv").read_text())


if __name__ == "__main__":
    main()
