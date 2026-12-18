import numpy as np
from sklearn.ensemble import RandomForestRegressor


def forest(x, y, params, cfg):
    rf = RandomForestRegressor(random_state=cfg["seed"], warm_start=True, **params)
    total = np.zeros((len(x)-len(y), y.shape[1]))
    for n in cfg["forest_rounds"]:
        start = len(getattr(rf, "estimators_", []))
        rf.set_params(n_estimators=n)
        rf.fit(x[:len(y)], y)
        for tree in rf.estimators_[start:]:
            total += tree.predict(x[len(y):])
        yield total / n, [n], []
