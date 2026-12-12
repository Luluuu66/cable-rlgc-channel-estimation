import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from .ridge import linear_kernel
from src.utils.paths import config

grid = config("models/lssvm")
LAMBDAS = 10.0 ** np.array(grid["lambda_exponents"])
WIDTHS = grid["widths"]


def kernel(x, train, query, width):
    if width is None:
        return linear_kernel(x, train, query)
    return np.exp(-cdist(x[query], x[train], "sqeuclidean") / (2 * width ** 2))


def predict(k, q, y, lam):
    # Center both kernels against train only. This leaves the intercept unpenalized.
    col = k.mean(axis=0)
    kc = k - col - col[:, None] + col.mean()
    qc = q - col - q.mean(axis=1, keepdims=True) + col.mean()
    kc.flat[:: len(k) + 1] += lam
    # Solve for query weights once, shared across all complex output bins.
    w = solve(kc, qc.T, assume_a="pos").T
    mu = y.mean(axis=0)
    return mu + w @ (y - mu)
