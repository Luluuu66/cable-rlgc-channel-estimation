from src.utils.paths import config
import numpy as np

TRAIN = config("training")
ROUNDS = TRAIN["rounds"]
import xgboost as xgb


def boost(x, y):
    params = dict(config("models/xgboost"), seed=TRAIN["seed"])
    ds = xgb.QuantileDMatrix(
        x[: len(y)], label=y[:, 0], max_bin=params["max_bin"], nthread=params["nthread"]
    )
    query = xgb.DMatrix(x[len(y) :], nthread=params["nthread"])
    preds = np.empty((len(ROUNDS), len(x) - len(y), y.shape[1]))
    for j in range(y.shape[1]):
        ds.set_label(np.ascontiguousarray(y[:, j]))
        model = xgb.train(params, ds, num_boost_round=max(ROUNDS))
        for i, n in enumerate(ROUNDS):
            preds[i, :, j] = model.predict(query, iteration_range=(0, n))
    return preds
