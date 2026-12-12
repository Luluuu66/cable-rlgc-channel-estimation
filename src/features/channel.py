import numpy as np
from src.training import regression as base
from src.utils.paths import config
from .statistical import band_stats


def features(h, db, v, tr):
    count = config("features")["input_components"]

    def norm(x):
        return base.normalize(x, tr)

    raw = norm(h)

    def add(x):
        return np.hstack((raw, x)) / np.sqrt(2)

    xs = dict(
        A=raw,
        B=add(norm(v[:, :4])),
        C=add(norm(v[:, 4:])),
        D=add(norm(v)),
        E=add(norm(band_stats(db))),
        F=norm(v),
    )
    var = {}
    for name, z in [("db", db), ("complex", h)]:
        z = z - z[tr].mean(0)
        _, s, vt = np.linalg.svd(z[tr], full_matrices=False)
        pc = norm(z @ vt[:count].T)
        xs[name] = pc
        xs["H_" + name] = add(pc)
        var[name] = (s[:count] ** 2).sum() / (s ** 2).sum()
    return xs, var
