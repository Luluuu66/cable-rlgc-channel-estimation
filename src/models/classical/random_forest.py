from src.utils.paths import config
import numpy as np

TRAIN = config("training")
ROUNDS = TRAIN["rounds"]
from sklearn.ensemble import RandomForestRegressor


def forest(x, y):
    rf = RandomForestRegressor(
        random_state=TRAIN["seed"], warm_start=True, **config("models/random_forest")
    )
    predictions = []
    for n in ROUNDS:
        rf.set_params(n_estimators=n)
        rf.fit(x[: len(y)], y)
        predictions.append(rf.predict(x[len(y) :]))
    return np.array(predictions)
