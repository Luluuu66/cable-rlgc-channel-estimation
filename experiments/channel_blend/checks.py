"""Synthetic and model-interface checks, independent of the test outcomes."""
import unittest
import numpy as np
from threadpoolctl import threadpool_limits
import design as d
from blend import mix,moments,ratio,h2_fit,h2_apply,channel_features
from predict import Predictor

class BlendChecks(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(601)
        self.h=rng.normal(size=(11,928))+1j*rng.normal(size=(11,928))
        self.b=rng.normal(size=self.h.shape)+1j*rng.normal(size=self.h.shape)
        self.p=rng.normal(size=self.h.shape)+1j*rng.normal(size=self.h.shape)
    def test_convex_projection(self):
        raw=np.array([-.5,.12,.75,1.5])
        z=self.b+np.tile(np.repeat(raw,232),(11,1))*(self.p-self.b)
        n,q=moments(z,self.p,self.b)
        np.testing.assert_allclose(ratio(n,q),np.broadcast_to(raw.clip(0,1),(11,4)),atol=1e-12,rtol=0)
        np.testing.assert_allclose(mix(self.p,self.b,np.zeros((1,4))),self.b)
        np.testing.assert_allclose(mix(self.p,self.b,np.ones((1,4))),self.p)
        with self.assertRaises(ValueError):
            mix(self.p,self.b,raw[None,:])
    def test_tied_experts(self):
        n,q=moments(self.h,self.b,self.b)
        np.testing.assert_array_equal(ratio(n,q),np.zeros((11,4)))
        np.testing.assert_array_equal(mix(self.b,self.b,ratio(n,q)),self.b)
    def test_static_optimum(self):
        n,q=moments(self.h,self.p,self.b)
        w=ratio(n.sum(0,keepdims=True),q.sum(0,keepdims=True))
        score=lambda a:np.mean(abs(mix(self.p,self.b,a)-self.h)**2)
        self.assertTrue(all(score(w)<=score(np.full((1,1),a))+1e-12 for a in np.linspace(0,1,101)))
    def test_per_bin_complex_coefficients(self):
        y=12-4j+(1+3j)*self.h**2
        np.testing.assert_allclose(h2_apply(h2_fit(self.h,y),self.h),y,rtol=0,atol=1e-10)
    def test_features_single_row(self):
        f=channel_features(self.h,np.arange(len(self.h)))
        self.assertEqual(f.shape,(11,34))
        np.testing.assert_allclose(channel_features(self.h[3:4],np.array([3])),f[3:4])
    def test_portable_h_only(self):
        model=Predictor(d.OUT/"hybrid_fit1.npz")
        h=self.h/50
        z,w=model.predict(h)
        solo,v=model.predict(h[0])
        np.testing.assert_allclose(z[0],solo[0],atol=1e-6,rtol=0)
        np.testing.assert_allclose(w[:1],v,atol=1e-12,rtol=0)
        self.assertTrue(np.all((w>=0)&(w<=1)))
        for invalid in (abs(h),h[:,:900],np.full_like(h,np.nan),h[:0]):
            with self.assertRaises(ValueError):
                model.predict(invalid)

if __name__=="__main__":
    with threadpool_limits(limits=1):
        unittest.main()
