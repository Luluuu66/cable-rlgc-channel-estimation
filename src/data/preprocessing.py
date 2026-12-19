import numpy as np


def fit_normalizer(training):
    """Learn one block's center and scale once, including constant columns."""
    mean = training.mean(axis=0)
    sd = training.std(axis=0)
    scale = np.where(sd > 0, sd, 1)
    root_dim = np.sqrt(training.shape[1])

    def transform(x):
        return (x - mean) / scale / root_dim

    return transform


def normalize(x, train):
    return fit_normalizer(x[train])(x)
