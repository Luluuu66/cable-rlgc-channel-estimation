import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import paths
from prepare import OUT, KEYS, np, sys
import time
from src.models.classical.random_forest import forest, ROUNDS
from src.models.classical.xgboost_model import boost as xgb
from src.models.classical.lightgbm_model import boost as lgb

MODELS = {"RF": forest, "XGB": xgb, "LGB": lgb}


def main(method, key):
    t = time.time()
    x = np.load(OUT / (key + ".npy"))
    with np.load(OUT / "targets.npz") as d:
        y = d["train"]
        assert x.shape[0] == 4200 and y.shape == (
            2940,
            paths.config("features")["output_components"],
        )
        p = MODELS[method](x, y)
        assert np.isfinite(p).all()
        val = np.tile(d["val"], (7, 1))
        err = [
            np.sqrt(2 * np.mean((a[:630] * d["sd"] @ d["basis"] + d["mean"] - val) ** 2)) for a in p
        ]
        i = np.argmin(err)
        full = (p[i, 630:] * d["sd"]) @ d["basis"] + d["mean"]
        pred = (full[:, :928] + 1j * full[:, 928:]).reshape(7, 90, 928)
        np.savez(
            OUT / f"{method}_{key}.npz",
            pred=pred,
            rounds=ROUNDS,
            val=err,
            best=ROUNDS[i],
            scores=p[i],
            sample=d["sample"],
        )
    print(method, key, np.round(err, 4), round(time.time() - t, 1), flush=True)


if __name__ == "__main__":
    for key in KEYS:
        for method in sys.argv[1:] or MODELS:
            main(method, key)
