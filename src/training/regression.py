"""Common selection for the single-SNR experiments and the paired length pilot."""
from src.models.classical.lssvm import WIDTHS, LAMBDAS, kernel, predict, rbf_grid
from src.data.data_loader import load
from src.data.preprocessing import normalize
from src.evaluation.metrics import metrics


def validation_grid(x, y, train, validation, *, linear=False):
    """Fit using only training rows. Return every validation score in grid order."""
    if linear:
        candidates = [(None, kernel(x, train, train, None), kernel(x, train, validation, None))]
    else:
        candidates = rbf_grid(x, train, validation, WIDTHS)
    train_y, valid_y = y[train], y[validation]
    for width, k, q in candidates:
        for lam in LAMBDAS:
            pred = predict(k, q, train_y, lam)
            yield dict(width=width, lam=lam, **metrics(valid_y, pred))
