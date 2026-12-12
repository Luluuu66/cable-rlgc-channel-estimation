import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import paths


import numpy as np

ROOT = Path(__file__).resolve().parent
from src.training import mixed as ex

OUT = paths.result("06_model_comparison")
OUT.mkdir(exist_ok=True)
KEYS = paths.config("features")["tree_inputs"]


def prepare():
    a, tr, va, te, y, h, db, v = ex.data()
    ids = lambda idx: np.concatenate([idx + i * 600 for i in range(7)])
    t = ids(tr)
    order = np.r_[t, ids(va), ids(te)]
    assert len(np.unique(order)) == 4200
    norm = lambda z: ex.base.normalize(z, t)
    b = db.reshape(4200, 4, 232)
    z = db - db[t].mean(0)
    _, _, axes = np.linalg.svd(z[t], full_matrices=False)
    aux = [
        v,
        np.c_[b.mean(2), b.std(2)],
        z @ axes[: paths.config("features")["input_components"]].T,
    ]
    raw = norm(h)
    for i, k in enumerate(KEYS):
        x = raw if not i else np.c_[raw, norm(aux[i - 1])] / np.sqrt(2)
        np.save(OUT / (k + ".npy"), np.ascontiguousarray(x[order], dtype="f"))
    Y = np.c_[y.real, y.imag]
    mean = Y[tr].mean(0)
    _, s, vt = np.linalg.svd(Y[tr] - mean, full_matrices=False)
    basis = vt[: paths.config("features")["output_components"]]
    scores = (Y - mean) @ basis.T
    sd = scores[tr].std(0)
    ratio = np.cumsum(s * s) / np.sum(s * s)
    np.testing.assert_allclose(basis @ basis.T, np.eye(128), atol=1e-10)
    np.savez(
        OUT / "targets.npz",
        mean=mean,
        basis=basis,
        sd=sd,
        ratio=ratio,
        train=np.tile(scores[tr] / sd, (7, 1)).astype("f"),
        val=Y[va],
        test=Y[te],
        sample=a["sample_id"][te],
        family=a["family_id"][te],
        freq=a["freq_hz"],
    )
    print(ratio[[63, 127, 255]])


if __name__ == "__main__":
    prepare()
