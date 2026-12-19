"""Feature E for nested training subsets and paired stress tests."""
import numpy as np

from src.features.statistical import band_stats
from src.models.classical.block_rbf import predict_batches


def channel_features(h):
    """Convert complex rows to unscaled real, imaginary and band features."""
    db = 20 * np.log10(np.maximum(abs(h), 1e-12))
    return np.c_[h.real, h.imag, band_stats(db)]


def predict_e(features, ids, y, queries, cfg, scratch=None):
    """Fit only on ids. Each query has shape (SNR, sample, feature)."""
    levels, _, dim = features.shape
    shape = (levels * len(ids), dim)
    if scratch is None:
        x = np.empty(shape)
    else:
        # Callers supply a private temporary directory for this run.
        x = np.memmap(scratch / "scaled_train.dat", mode="w+", dtype=np.float64, shape=shape)
    for j in range(levels):
        x[j*len(ids):(j+1)*len(ids)] = features[j, ids]
    mean = x.mean(0)
    x -= mean
    sd = np.sqrt(np.einsum("ij,ij->j", x, x) / len(x))
    sd[sd == 0] = 1
    raw = 2 * y.shape[1]
    sd[:raw] *= np.sqrt(2 * raw)
    sd[raw:] *= np.sqrt(2 * (dim - raw))
    x /= sd
    scaled = ((q.reshape(-1, dim) - mean) / sd for q in queries)
    return predict_batches(x, y[ids], scaled, width=cfg["width"], lam=cfg["lam"], scratch=scratch)


def validation_loss(ids, features, scratch, y, valid, cfg):
    pred, = predict_e(features, ids, y, [features[:, valid]], cfg, scratch)
    n = len(valid)
    loss = abs(pred.reshape(len(features), n, -1) - y[valid]) ** 2
    return loss.reshape(len(features), n // 2, 2, -1).mean((2, 3))
