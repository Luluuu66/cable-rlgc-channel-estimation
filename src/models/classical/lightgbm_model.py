from src.utils.paths import config
import numpy as np

TRAIN = config("training")
ROUNDS = TRAIN["rounds"]
import lightgbm as lgb


def boost(x, y):
    params = dict(config("models/lightgbm"), seed=TRAIN["seed"])
    test = x[len(y) :]
    ds = lgb.Dataset(
        x[: len(y)], label=np.ascontiguousarray(y[:, 0]), params=params, free_raw_data=False
    )
    ds.construct()
    preds = np.empty((len(ROUNDS), len(test), y.shape[1]))
    for j in range(y.shape[1]):
        ds.set_label(np.ascontiguousarray(y[:, j]))
        model = lgb.train(params, ds, num_boost_round=max(ROUNDS))
        for i, n in enumerate(ROUNDS):
            preds[i, :, j] = model.predict(test, num_iteration=n, num_threads=params["num_threads"])
    return preds
