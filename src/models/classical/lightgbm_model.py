import numpy as np
import lightgbm as lgb


def boost(x, y, val, params, cfg):
    n = len(y)
    train = lgb.Dataset(x[:n], params=params, free_raw_data=False).construct()
    valid = lgb.Dataset(x[n:n+len(val)], reference=train, params=params, free_raw_data=False).construct()
    for target, truth in zip(y.T, val.T):
        train.set_label(np.ascontiguousarray(target))
        valid.set_label(np.ascontiguousarray(truth))
        history = {}
        model = lgb.train(
            dict(params, metric="rmse"), train, num_boost_round=cfg["max_rounds"],
            valid_sets=[valid], valid_names=["val"],
            callbacks=[lgb.early_stopping(cfg["patience"], verbose=False),
                       lgb.record_evaluation(history)],
        )
        yield model.predict(x[n:], num_threads=1), model.best_iteration, history["val"]["rmse"]
