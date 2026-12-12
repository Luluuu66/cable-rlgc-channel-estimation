"""Reconstruct all 4 feature matrices with phase 09 and audit output projection."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import paths
from prepare import OUT, KEYS, np, ex


def verify():
    a, tr, va, te, y, h, db, v = ex.data()
    indices = lambda ids: np.concatenate([ids + j * 600 for j in range(7)])
    t = indices(tr)
    order = np.r_[t, indices(va), indices(te)]
    xs, _ = ex.features(h, db, v, t)
    for k in KEYS:
        np.testing.assert_allclose(xs[k][order], np.load(OUT / (k + ".npy")), rtol=1e-6, atol=1e-8)
    d = np.load(OUT / "targets.npz")
    z = np.c_[y.real, y.imag]
    np.testing.assert_allclose(d["mean"], z[tr].mean(0))
    np.testing.assert_allclose(
        d["train"], np.tile((z[tr] - d["mean"]) @ d["basis"].T / d["sd"], (7, 1)), atol=1e-5
    )
    np.testing.assert_array_equal(d["val"], z[va])
    np.testing.assert_array_equal(d["test"], z[te])
    np.testing.assert_array_equal(d["family"], a["family_id"][te])
    assert len(set(a["family_id"][tr]) & set(a["family_id"][te])) == 0
    residual = z[te] - d["mean"]
    error = residual - (residual @ d["basis"].T) @ d["basis"]
    np.testing.assert_allclose(error @ d["basis"].T, 0, atol=1e-9)
    print("Inputs and targets verified", np.sqrt((error ** 2).sum() / 90 / 928))


if __name__ == "__main__":
    verify()
