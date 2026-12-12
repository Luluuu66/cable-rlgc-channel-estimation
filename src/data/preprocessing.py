import numpy as np


def normalize(x, train):
    sd = x[train].std(axis=0)
    return (x - x[train].mean(axis=0)) / np.where(sd > 0, sd, 1) / np.sqrt(x.shape[1])
