import numpy as np
from src.training import regression as base


def band_stats(db):
    bands = db.reshape(len(db), 4, 232)
    return np.column_stack((bands.mean(2), bands.std(2)))


def designs(obs, raw, vmd, train):
    h = base.normalize(raw, train)
    stats = band_stats(obs["H_est_db"].T)

    def add(x):
        return np.column_stack((h, base.normalize(x, train))) / np.sqrt(2)

    return dict(
        A=h,
        B=add(vmd[:, :4]),
        C=add(vmd[:, 4:]),
        D=add(vmd),
        E=add(stats),
        F=base.normalize(vmd, train),
    )
