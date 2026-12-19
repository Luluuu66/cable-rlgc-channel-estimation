"""Fit E/P with the original kernel and a free intercept. No cable parameters."""
import json
import sys

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh

from simulation import ROOT

sys.path.insert(0, str(ROOT))
from src.data.preprocessing import fit_normalizer
from src.features.statistical import band_stats

GRID = ROOT / "configs/models/lssvm.yaml"
FIXED = (1., 1e-6)


def rotate(h, k):
    """Unit phase to power k. Define arg(0)=0 as in np.angle."""
    return np.exp(1j*k*np.angle(h))


def targets(h, z, k):
    b = z.mean(0)
    return z if k == 0 else (z-b)*rotate(h, -k)


def restore(h, val, b, k):
    return val if k == 0 else b+val*rotate(h, k)


def inputs(h):
    return np.c_[h.real, h.imag], band_stats(20*np.log10(np.maximum(np.abs(h), 1e-12)))


def distance(x, train):
    d = x@train.T
    d *= -2
    d += np.einsum("ij,ij->i", train, train)
    d += np.einsum("ij,ij->i", x, x)[:, None]
    np.maximum(d, 0., out=d)
    if x is train:
        np.fill_diagonal(d, 0.)
    return d


def kernel(d, width):
    return np.exp(d/(-2*width**2))


def centered(d, width):
    kk = kernel(d, width)
    col = kk.mean(0)
    return kk-col-col[:, None]+col.mean(), col


def reals(a):
    return np.ascontiguousarray(a).view(np.float64)


def cmplx(a):
    return np.ascontiguousarray(a).view(np.complex128)


def score_h2(h, z, obs):
    """Independent per-bin complex ordinary least squares with intercept."""
    q = h*h
    center = q.mean(0)
    q -= center
    base = z.mean(0)
    denom = (np.abs(q)**2).sum(0)
    assert np.all(denom > 0)
    slope = (q.conj()*(z-base)).sum(0)/denom
    return base+(obs*obs-center)*slope


class Regression:
    def __init__(self, h, z):
        self.h, self.z, self.base = h, z, z.mean(0)
        self.norm = [fit_normalizer(block) for block in inputs(h)]
        self.x = self.transform(h)
        self.d = distance(self.x, self.x)
        self.fit = {}

    def transform(self, obs):
        scaled = [norm(x) for norm, x in zip(self.norm, inputs(obs))]
        return np.column_stack(scaled)/np.sqrt(2.)

    def select(self, hv, zv):
        """At each width reuse eigenvectors across the 11 regularization values."""
        grid = json.loads(GRID.read_text(encoding="utf8"))
        dv = distance(self.transform(hv), self.x)
        objectives = []
        for k in (0, 2):
            y = targets(self.h, self.z, k)
            v = zv if k == 0 else (zv-self.base)*rotate(hv, -k)
            # Rotation has unit modulus; complex squared loss is unchanged.
            objectives.append((reals(y-y.mean(0)), reals(v-y.mean(0))))
        trials = []
        for width in grid["widths"]:
            kc, col = centered(self.d, width)
            q = kernel(dv, width)-col
            q -= q.mean(1, keepdims=True)
            d, u = eigh(kc, check_finite=False)
            left = q@u
            # Project the losses instead of forming a prediction for every frequency.
            for k, (y, v) in zip((0, 2), objectives):
                right = u.T@y
                for e in grid["lambda_exponents"]:
                    lam = 10.**e
                    if d.min()+lam <= 0:
                        raise ArithmeticError("Nonpositive regularized eigenvalue")
                    err = (left/(d+lam))@right-v
                    loss = np.sqrt(np.mean(err**2)*2)
                    trials.append(dict(k=k, width=width, lam=lam, rmse=float(loss)))
        assert len(trials) == 154 and all(np.isfinite(t['rmse']) for t in trials)
        params = []
        for k in (0, 2):
            best = min((t for t in trials if t['k'] == k), key=lambda t: t['rmse'])
            pair = best["width"], best["lam"]
            params.append(pair)
            # Independent Cholesky refit; check the actual decoded loss.
            err = self.predict(hv, [(k, pair)])[0]-zv
            np.testing.assert_allclose(np.sqrt(np.mean(abs(err)**2)), best["rmse"],
                                       rtol=1e-7, atol=1e-7)
        return params, trials

    def coefficients(self, k, width, lam):
        key = k, width, lam
        if key not in self.fit:
            y = targets(self.h, self.z, k)
            kc, col = centered(self.d, width)
            kc.flat[::len(kc)+1] += lam
            alpha = cho_solve(cho_factor(kc), reals(y-y.mean(0)))
            alpha -= alpha.mean(0)
            offset = reals(y.mean(0))-col@alpha
            self.fit[key] = alpha, offset
        return self.fit[key]

    def predict(self, obs, terms):
        d = distance(self.transform(obs), self.x)
        out = []
        for k, (width, lam) in terms:
            alpha, offset = self.coefficients(k, width, lam)
            value = cmplx(kernel(d, width)@alpha+offset)
            out.append(restore(obs, value, self.base, k))
        return out

    def compare(self, h, params):
        pred = self.predict(h, [(0, params[0]), (2, params[1])])
        pred.append(score_h2(self.h, self.z, h))
        if not all(np.isfinite(z).all() for z in pred):
            raise ArithmeticError("Nonfinite prediction")
        return pred
