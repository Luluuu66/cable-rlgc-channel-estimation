import numpy as np


def metrics(y, pred):
    e = np.abs(y - pred)
    mse = np.mean(e ** 2)
    nmse = mse / np.mean(np.abs(y) ** 2)
    return dict(rmse_ohm=np.sqrt(mse), mae_ohm=e.mean(), nmse=nmse, nmse_db=10 * np.log10(nmse))
