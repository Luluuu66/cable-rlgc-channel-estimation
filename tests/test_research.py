"""Fast, data-independent checks for shared experimental code."""
import unittest
import numpy as np
from scipy.spatial.distance import cdist

from src.data.preprocessing import fit_normalizer, normalize
from src.models.classical import lssvm
from src.models.classical.block_rbf import predict_batches
from src.models.classical.two_port import recover_impedance, length_estimator
from src.training import mixed
from src.training.learning_curve import channel_features, predict_e


class ResearchTests(unittest.TestCase):
    def test_two_port_complex_load(self):
        g = np.array([1e-4+0.01j, 2e-4+0.02j])
        z = np.array([35-1j, 34-0.5j])
        loads = np.array([[25-100j, 25-50j], [60+3j, 60+6j]])
        lengths = np.array([405., 1082.])
        a = np.cosh(lengths[:, None]*g)
        s = np.sinh(lengths[:, None]*g)
        v = a*loads + z*s
        i = s/z*loads + a
        h = loads/(v+50*i)
        np.testing.assert_allclose(recover_impedance(h, lengths, g, z, 50), v/i, atol=1e-11)

    def test_length_interpolation(self):
        g = 0.001 + 1j*np.linspace(0.02, 0.9, 100)
        z = np.full(len(g), 50.)
        lengths = np.array([300., 510.25, 1200.])
        h = .5*np.exp(-lengths[:, None]*g)
        np.testing.assert_allclose(length_estimator(g, z, 50)(h), lengths, atol=.02)

    def test_training_scaler_does_not_see_queries(self):
        train = np.array([[1., 3.], [3., 3.]])
        query = np.array([[7., 9.]])
        fitted = fit_normalizer(train)
        np.testing.assert_allclose(fitted(query), [[5/np.sqrt(2), 6/np.sqrt(2)]])
        np.testing.assert_allclose(fitted(np.vstack([query, 50*query]))[0], fitted(query)[0])

    def test_grid_matches_individual_kernels(self):
        x = np.random.default_rng(8).normal(size=(15, 5))
        tr, va = np.arange(8), np.arange(8, 15)
        for w, k, q in lssvm.rbf_grid(x, tr, va, lssvm.WIDTHS):
            np.testing.assert_array_equal(k, lssvm.kernel(x, tr, tr, w))
            np.testing.assert_array_equal(q, lssvm.kernel(x, tr, va, w))

    def test_block_distance_and_centering(self):
        x, z = np.random.default_rng(9).normal(size=(2, 301, 8))
        d = mixed.squared_distances(x, z)
        np.testing.assert_allclose(d, cdist(x, z, "sqeuclidean"), atol=1e-12)
        saved = d.copy()
        _, col = mixed.centered(mixed.squared_distances(z, z), 2)
        qc, _ = mixed.centered(d, 2, col)
        np.testing.assert_array_equal(d, saved)
        np.testing.assert_allclose(qc.mean(1), 0, atol=1e-12)

    def test_block_cholesky_matches_independent_kkt(self):
        rng = np.random.default_rng(101)
        train = rng.normal(size=(21, 5))
        y = rng.normal(size=(7, 4)) + 1j*rng.normal(size=(7, 4))
        q = rng.normal(size=(9, 5))
        k = np.exp(-cdist(train, train, "sqeuclidean")/8)
        kkt = np.ones((22, 22))
        kkt[0, 0] = 0
        kkt[1:, 1:] = k + np.eye(21)*1e-6
        coef = np.linalg.solve(kkt, np.vstack([np.zeros(4), np.tile(y, (3, 1))]))
        ref = coef[0] + np.exp(-cdist(q, train, "sqeuclidean")/8) @ coef[1:]
        pred = predict_batches(train, y, [q[:4], q[4:]], width=2, lam=1e-6, block=5)
        np.testing.assert_allclose(np.vstack(pred), ref, atol=1e-10)

    def test_noncontiguous_e_training_rows(self):
        rng = np.random.default_rng(92)
        h = rng.normal(size=(24, 928)) + 1j*rng.normal(size=(24, 928))
        y = h[:8].copy()
        x = channel_features(h).reshape(3, 8, -1)
        ids = np.array([4, 2, 6])
        val = np.array([7, 3])
        config = {"width": 2, "lam": 1e-6}
        pred, = predict_e(x, ids, y, [x[:, val]], config)
        tr = np.concatenate([ids + j*8 for j in range(3)])
        va = np.concatenate([val + j*8 for j in range(3)])
        flat = x.reshape(24, -1)
        design = np.c_[normalize(flat[:, :1856], tr), normalize(flat[:, 1856:], tr)] / np.sqrt(2)
        ref = lssvm.predict(lssvm.kernel(design, tr, tr, 2), lssvm.kernel(design, tr, va, 2),
                            np.tile(y[ids], (3, 1)), 1e-6)
        np.testing.assert_allclose(pred, ref, atol=1e-9)

    def test_invalid_snr_blocks(self):
        with self.assertRaises(ValueError):
            predict_batches(np.ones((3, 1)), np.ones((2, 1)), [], width=1, lam=.1)
