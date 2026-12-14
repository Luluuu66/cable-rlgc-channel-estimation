import numpy as np
import xgboost as xgb


def boost(x, y, val, params, cfg):
    """Reuse training bins across the independent PCA regressors in this worker."""
    n = len(y)
    opts = dict(max_bin=params["max_bin"], nthread=1)
    train = xgb.QuantileDMatrix(x[:n], **opts)
    valid = xgb.QuantileDMatrix(x[n:n+len(val)], ref=train, **opts)
    query = xgb.DMatrix(x[n:], nthread=1)
    for target, truth in zip(y.T, val.T):
        train.set_label(np.ascontiguousarray(target))
        valid.set_label(np.ascontiguousarray(truth))
        history = {}
        model = xgb.train(
            params, train, num_boost_round=cfg["max_rounds"], evals=[(valid, "val")],
            early_stopping_rounds=cfg["patience"], verbose_eval=False, evals_result=history,
        )
        best = model.best_iteration + 1
        yield model.predict(query, iteration_range=(0, best)), best, history["val"]["rmse"]
