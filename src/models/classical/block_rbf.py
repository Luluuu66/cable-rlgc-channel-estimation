"""Exact LS-SVM with one disk-backed factor shared by multiple query batches."""
import tempfile
import shutil

import numpy as np
from scipy.linalg.lapack import dpotrf, dpotrs


def _norm2(x):
    return np.einsum("ij,ij->i", x, x)


def _rbf(left, right, nl, nr, width):
    z = left @ right.T
    z *= -2
    z += nl[:, None]
    z += nr
    np.maximum(z, 0, out=z)
    z *= -0.5 / width**2
    return np.exp(z, out=z)


def predict_batches(train, targets, queries, *, width, lam, scratch=None, block=128):
    """Predict from pre-scaled SNR-major observations, with one label per cable.

    A=(K+lambda I). For each query k solve u=A^-1 k, b=A^-1 1.
    Free-intercept weights u+(1-sum(u))*b/sum(b) sum to one. Aggregate
    across identical labels *after* solving, never average input spectra.
    """
    n = len(train)
    if not len(targets) or n == 0 or n % len(targets):
        raise ValueError("Each SNR must have one training observation per label")
    if (not np.isfinite([width, lam]).all() or min(width, lam, block) <= 0
            or train.dtype != np.float64 or not np.isfinite(train).all()):
        raise ValueError("Expected finite float64 training rows and positive kernel settings")
    required = n * n * np.dtype(np.float64).itemsize
    if shutil.disk_usage(scratch or tempfile.gettempdir()).free < required:
        raise OSError(f"Gram matrix needs {required:,} bytes. Set TEMP to a larger volume.")
    norms = _norm2(train)
    results = []
    # The transpose exposes the upper C-order triangle as lower Fortran order.
    with tempfile.TemporaryFile(dir=scratch) as file:
        k = np.memmap(file, mode="w+", shape=(n, n), dtype=np.float64)
        try:
            for i in range(0, n, block):
                k[i:i+block, i:] = _rbf(train[i:i+block], train[i:], norms[i:i+block],
                                        norms[i:], width)
            np.fill_diagonal(k, 1 + lam)
            factor, info = dpotrf(k.T, lower=1, overwrite_a=1, clean=0)
            if info or not np.shares_memory(factor, k):
                raise np.linalg.LinAlgError(f"In-place Cholesky failed (info={info})")
            # Solve the intercept and queries jointly, as in the original
            # learning-curve solver. Check the system before trusting a fit.
            probes = np.unique([0, n//2, n-1])
            kernel_rows = _rbf(train[probes], train, norms[probes], norms, width)
            kernel_rows[np.arange(len(probes)), probes] = 1 + lam
            for query in queries:
                q = np.ones((len(query)+1, n))
                for i in range(0, len(query), block):
                    chunk = query[i:i+block]
                    q[i:i+len(chunk)] = _rbf(chunk, train, _norm2(chunk), norms, width)
                expected = q[:, probes].T.copy()
                sol, info = dpotrs(factor, q.T, lower=1, overwrite_b=1)
                if info:
                    raise np.linalg.LinAlgError(f"Prediction solve failed (info={info})")
                np.testing.assert_allclose(kernel_rows @ sol, expected, rtol=0, atol=1e-7)
                w = sol.T.reshape(len(q), -1, len(targets)).sum(1)
                del q, sol
                bias = w[-1] / w[-1].sum()
                weights = w[:-1] + (1 - w[:-1].sum(1, keepdims=True)) * bias
                np.testing.assert_allclose(weights.sum(1), 1, atol=1e-9, rtol=0)
                results.append(weights @ targets)
        finally:
            # Release the file mapping before TemporaryFile closes it on Windows.
            factor = None
            del k
    return results
