"""Tune on validation families only. Test predictions never enter selection."""
import json
import sys
from pathlib import Path
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from joblib import Parallel, delayed, parallel_config
from sklearn.model_selection import ParameterGrid
from prepare import OUT, KEYS, np
from src.utils import paths
from src.models.classical.random_forest import forest
from src.models.classical.xgboost_model import boost as xgb
from src.models.classical.lightgbm_model import boost as lgb

CFG = paths.config("training")
NAMES = {"XGB": "xgboost", "LGB": "lightgbm", "RF": "random_forest"}


def chunk(method, x, y, val, params):
    run = xgb if method == "XGB" else lgb
    return list(run(x, y, val, dict(params, seed=CFG["seed"]), CFG))


def candidates(method, x, y, val, params):
    if method == "RF":
        yield from forest(x, y, params, CFG)
        return
    parts = np.array_split(np.arange(y.shape[1]), CFG["workers"])
    with parallel_config(backend="loky", inner_max_num_threads=1):
        blocks = Parallel(n_jobs=len(parts))(
            delayed(chunk)(method, x, y[:, ids], val[:, ids], params) for ids in parts
        )
    pred, rounds, curves = zip(*(item for block in blocks for item in block))
    yield np.column_stack(pred), rounds, curves


def main(method, key):
    t = monotonic()
    x = np.load(OUT / (key + ".npy"), mmap_mode="r")
    with np.load(OUT / "targets.npz") as d:
        y, sd, basis, mean = (d[k] for k in ("train", "sd", "basis", "mean"))
        val = np.tile(d["val"], (7, 1))
        z = ((val - mean) @ basis.T / sd).astype("f")
        sample = d["sample"]
    assert len(x) == len(y) + 2 * len(val) == 4200
    config = paths.config("models/" + NAMES[method])
    grid = ParameterGrid({k: v if isinstance(v, list) else [v] for k, v in config.items()})
    rows = []
    best = np.inf
    for params in grid:
        for p, rounds, curves in candidates(method, x, y, z, params):
            assert np.isfinite(p).all() and min(rounds) > 0
            estimate = (p[:len(val)] * sd) @ basis + mean
            err = np.sqrt(2 * np.mean((estimate - val) ** 2))
            rows.append(dict(params=params, rounds=list(map(int, rounds)), rmse=float(err)))
            if err < best:
                best, scores, selected, history = err, p.copy(), len(rows)-1, curves
            print(method, key, len(rows), min(rounds), max(rounds), round(err, 6),
                  round(monotonic()-t, 1), flush=True)
    full = (scores[len(val):] * sd) @ basis + mean
    pred = (full[:, :928] + 1j * full[:, 928:]).reshape(7, 90, 928)
    np.savez_compressed(
        OUT / f"{method}_{key}.npz", pred=pred, scores=scores, sample=sample,
        best=rows[selected]["rounds"], params=json.dumps(rows[selected]["params"]),
        search=json.dumps(rows), selected=selected, history=json.dumps(history),
    )


if __name__ == "__main__":
    for method in sys.argv[1:] or NAMES:
        for key in KEYS:
            main(method, key)
