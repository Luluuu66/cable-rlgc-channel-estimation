import numpy as np
from src.data.preprocessing import normalize as scale
from src.features.statistical import band_stats
from src.utils.paths import config


def fusion(h, db, v, tr):
    normalize = lambda x: scale(x, tr)
    count = config("features")["input_components"]
    stat = normalize(band_stats(db))
    z = db - db[tr].mean(0)
    _, s, vt = np.linalg.svd(z[tr], full_matrices=False)
    pc = normalize(z @ vt[:count].T)
    combined = np.hstack([stat, pc]) / np.sqrt(2)
    full = np.hstack([normalize(h), combined]) / np.sqrt(2)
    for x in [full, combined]:
        np.testing.assert_allclose(np.mean((x[tr] ** 2).sum(1)), 1)
    return dict(full=full, short=combined), dict(db=(s[:count] ** 2).sum() / (s ** 2).sum())
