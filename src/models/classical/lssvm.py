import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from .ridge import linear_kernel
from src.utils.paths import config

grid = config("models/lssvm")
LAMBDAS = 10.0 ** np.array(grid["lambda_exponents"])
WIDTHS = grid["widths"]


def rbf_from_distance(distance, width):
    """Return a new Gram matrix, keeping squared distances for the next width."""
    if not np.isfinite(width) or width <= 0:
        raise ValueError("RBF width must be positive and finite")
    scaled = -distance / (2 * width ** 2)
    return np.exp(scaled, out=scaled)


def rbf_grid(x, train, validation, widths):
    """Compute high-dimensional distances once for all width candidates."""
    xt = x[train]
    train_dist = cdist(xt, xt, "sqeuclidean")
    valid_dist = cdist(x[validation], xt, "sqeuclidean")
    for width in widths:
        yield width, rbf_from_distance(train_dist, width), rbf_from_distance(valid_dist, width)


def kernel(x, train, query, width):
    if width is None:
        return linear_kernel(x, train, query)
    return rbf_from_distance(cdist(x[query], x[train], "sqeuclidean"), width)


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
