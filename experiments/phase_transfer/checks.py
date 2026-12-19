"""Small deterministic checks on synthetic inputs. Does not read v1 predictions."""
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

import simulation as sim
from models import Regression, restore, rotate, score_h2, targets
from run import score
from src.models.classical import lssvm
from verify import reference, ref_truth


class TestPhaseTransfer(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(317)
        shape = (20, sim.NF, 2)
        h = (rng.normal(size=shape) + 1j*rng.normal(size=shape))
        self.h, self.query = h[:16, :, 0], h[16:, :, 0]
        self.z = 48+h[:16, :, 1]

    def test_phase_is_reversible_for_known_targets(self):
        self.h[0, 0] = 0.
        self.h[1, :4] = [1, -1, 1j, -1j]
        for k in (-2, 0, 1, 2):
            y = targets(self.h, self.z, k)
            z = restore(self.h, y, self.z.mean(0), k)
            np.testing.assert_allclose(z, self.z, atol=1e-12, rtol=0)
            np.testing.assert_allclose(abs(rotate(self.h, k)), 1, atol=1e-14, rtol=0)
        self.assertEqual(rotate(self.h, 2)[0, 0], 1.)

    def test_known_complex_slope_and_intercept(self):
        a = 2+1j*np.linspace(-4, 4, sim.NF)
        b = np.linspace(1, 5, sim.NF)+3j
        pred = score_h2(self.h, a+b*self.h**2, self.query)
        np.testing.assert_allclose(pred, a+b*self.query**2, atol=1e-12, rtol=0)

    def test_original_and_independent_solvers(self):
        model = Regression(self.h, self.z)
        param = [(1., 1e-6), (2., 1e-4)]
        got = model.compare(self.query, param)
        features = np.row_stack([model.x, model.transform(self.query)])
        train = slice(None, len(self.h))
        query = slice(len(self.h), None)
        for j, (width, lam) in enumerate(param):
            gram = lssvm.kernel(features, train, train, width)
            q = lssvm.kernel(features, train, query, width)
            y = targets(self.h, self.z, j*2)
            yhat = lssvm.predict(gram, q, y, lam)
            truth = restore(self.query, yhat, self.z.mean(0), j*2)
            np.testing.assert_allclose(got[j], truth, atol=1e-9, rtol=0)
        expected = reference(self.h, self.z, self.query, param)
        np.testing.assert_allclose(got, expected, atol=1e-9, rtol=0)

    def test_query_rows_do_not_influence_one_another(self):
        reg = Regression(self.h, self.z)
        param = [(1., 1e-6)]*2
        alone = np.array(reg.compare(self.query[:1], param))
        modified = self.query.copy()
        modified[1:] *= 1e5
        grouped = np.array(reg.compare(modified, param))[:, :1, :]
        np.testing.assert_allclose(grouped, alone, atol=1e-9, rtol=0)

    def test_loads_and_analytical_impedance(self):
        r = np.array([20., 72.5, 105.])
        lengths = np.array([401., 802., 1080.])
        for kind, reactance in zip(sim.LOAD, (0., 0., 0., -25., 25.)):
            at_10 = sim.impedance(r, kind, np.array([1e7]))
            np.testing.assert_allclose(at_10[:, 0], r+1j*reactance)
            expected = ref_truth(lengths, r, kind)
            np.testing.assert_allclose(sim.truth(lengths, r, kind), expected,
                                       rtol=0, atol=1e-10)

    def test_paired_loads_and_separated_rng(self):
        dev, ll, q = sim.design()
        self.assertEqual(len(np.unique(np.r_[dev[:, :, 0].ravel(), ll.ravel()])),
                         sim.REPS*(sim.TRAIN+sim.VALID)+sim.BLOCKS*len(sim.LENGTH))
        for i in range(len(sim.LENGTH)):
            for j, (a, b) in enumerate([(25,100),(15,25),(100,110),(25,100),(25,100)]):
                lengths, r = sim.test_design(ll, q, i, j)
                np.testing.assert_array_equal(lengths, np.repeat(ll[:, i], 2))
                np.testing.assert_allclose((r-a)/(b-a), q.ravel(), atol=1e-14, rtol=0)
        clean = np.zeros_like(self.h)
        sd = np.ones(len(clean))
        def noise(snr, *key):
            return sim.observe(clean, sd, snr, *key)*10**(snr/20)
        a = noise(20, 1, 0)
        np.testing.assert_array_equal(a, noise(20, 1, 0))
        for other in (noise(20, 1, 1), noise(20, 2, 0, 0), noise(10, 1, 0)):
            self.assertFalse(np.allclose(a, other))

    def test_scoring_averages_squared_magnitude(self):
        z = np.zeros((sim.BLOCKS*2, 2), dtype=complex)
        pattern = np.arange(1, 2*sim.BLOCKS+1).reshape(-1, 1)
        residual = pattern*np.array([3j, 4])
        pred = [[z+(j+3*i)*residual for j in range(3)] for i in range(2)]
        loss = score(z, pred)
        for i in range(2):
            for j in range(3):
                np.testing.assert_allclose(loss[i, j], 12.5*((j+3*i)*pattern.reshape(-1, 2))**2)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        unittest.main()
