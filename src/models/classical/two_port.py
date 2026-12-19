"""Privileged reference for a uniform reciprocal line with known propagation."""
import numpy as np


def recover_impedance(h, lengths, gamma, zc, source_ohm):
    """Eliminate the unknown load using AD-BC=1 and H=Vload/Vopen."""
    electrical_length = np.asarray(lengths)[..., None] * gamma
    b = zc * np.sinh(electrical_length)
    d = np.cosh(electrical_length)
    denominator = d - h
    if not np.isfinite(denominator).all() or np.any(denominator == 0):
        raise ValueError("Singular or invalid reciprocal line")
    return (b + source_ohm*h) / denominator


def length_estimator(gamma, zc, source_ohm):
    """Coarse normalized direct-wave correlation with local parabolic refinement."""
    grid = np.arange(300., 1201.)
    templates = zc/(zc + source_ohm) * np.exp(-grid[:, None]*gamma)
    templates /= np.linalg.norm(templates, axis=1, keepdims=True)
    templates = templates.conj().T

    def estimate(h):
        score = (h @ templates).real
        best = score.argmax(1)
        i = np.arange(len(h))
        peak = score[i, best]
        left = score[i, np.maximum(best-1, 0)]
        right = score[i, np.minimum(best+1, len(grid)-1)]
        curvature = 2*peak - left - right
        interior = (best > 0) & (best < len(grid)-1) & (curvature > 0)
        offset = np.divide((right-left)/2, curvature, out=np.zeros_like(peak), where=interior)
        return grid[best] + offset

    return estimate
