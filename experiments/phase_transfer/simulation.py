"""Fresh paired design. No labels in the test-observation API."""
import csv
import hashlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V2 = ROOT / "datasets/reference/01_cable_parameters/results/health_v1_v2/v2_rlgc.csv"
SEED = 202612190157
REPS, TRAIN, VALID, BLOCKS = 5, 210, 45, 180
LENGTH = ((400, 500), (500, 800), (800, 900), (900, 1000), (1000, 1100))
LOAD = ("R", "low", "high", "RC", "RL")
SNR = tuple(range(0, 31, 5))
FREQ = np.arange(64, 1921) * 15625
BINS = slice(0, 1856, 2)
NF = 928
METHOD = ("E", "P", "H2")
ARM = ("fixed20", "matched")


def sha(file):
    with open(file, "rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def stream(*labels):
    # No shared mutable RNG. Fields after the master key are all unsigned 32 bit.
    return np.random.Generator(np.random.PCG64([SEED, *map(int, labels)]))


def design():
    dev = np.empty((REPS, TRAIN+VALID, 3))
    for rep in range(REPS):
        rng = stream(1, rep)
        dev[rep, :, 0] = rng.uniform(500, 900, TRAIN+VALID)
        dev[rep, :, 1:] = rng.uniform(25, 100, (TRAIN+VALID, 2))
    lengths = np.column_stack([stream(2, k).uniform(a, b, BLOCKS)
                               for k, (a, b) in enumerate(LENGTH)])
    quantiles = stream(3).random((BLOCKS, 2))
    return dev, lengths, quantiles


def test_design(lengths, quantiles, i, j):
    bounds = {"low": (15, 25), "high": (100, 110)}
    a, b = bounds.get(LOAD[j], (25, 100))
    return np.repeat(lengths[:, i], 2), a+(b-a)*quantiles.ravel()


def audit_lengths(dev, lengths):
    from scipy.io import loadmat
    new = np.r_[dev[:, :, 0].ravel(), lengths.ravel()]
    assert len(np.unique(new)) == len(new)
    assert np.all((dev[:, :, 0] >= 500) & (dev[:, :, 0] < 900))
    assert np.all(dev[:, :, 1] != dev[:, :, 2])
    for k, (a, b) in enumerate(LENGTH):
        assert np.all((lengths[:, k] >= a) & (lengths[:, k] < b))
    # Inspect historical length metadata only. Do not open other blind labels.
    prev = []
    for path in (ROOT/"datasets/healthy").glob("*/samples.csv"):
        with path.open(encoding="utf-8-sig") as f:
            prev.extend(float(r["length_m"]) for r in csv.DictReader(f))
    prev = prev + list(500+500*np.random.RandomState(20261219).rand(150))
    for key in [20261219, 20261220]:
        rng = np.random.RandomState(key)
        for a, w, n in [(500, 400, 255), (800, 100, 45), (900, 100, 45)]:
            prev.extend(a+w*rng.rand(n))
    for path in (ROOT/"datasets/processed/generalization").glob("*.mat"):
        vals = loadmat(path, variable_names=["len"])
        if "len" in vals:
            prev.extend(vals["len"].ravel())
    pilot = ROOT/"datasets/processed/length_pilot.mat"
    if pilot.exists():
        prev.extend(loadmat(pilot, variable_names=["length_m"])["length_m"].ravel())
    old = np.unique(prev)
    if len(old):
        assert not np.intersect1d(np.round(new, 9), np.round(old, 9)).size
    return {"unique_new_lengths": len(new), "checked_historical_lengths": len(old),
            "length_collisions": 0}


def line_constants():
    f, r, l, g, c = np.loadtxt(V2, delimiter=",", skiprows=1).T
    idx = np.searchsorted(f, FREQ)
    np.testing.assert_array_equal(f[idx], FREQ)
    z = r[idx]+2j*np.pi*FREQ*l[idx]
    gamma = np.sqrt(z*(g[idx]+2j*np.pi*FREQ*c[idx]))
    return gamma, z/gamma


GAMMA, ZC = line_constants()


def impedance(r, kind, f):
    reactance = {"RC": -25*1e7/f, "RL": 25*f/1e7}.get(kind, 0.)
    return r[:, None]+1j*reactance


def channel(length, r, kind):
    """All active pilots. Same Vload / Vopen convention as layered_channel_model."""
    hs = np.empty((len(r), NF), complex)
    scales = np.empty(len(r))
    for start in range(0, len(r), 48):
        ii = slice(start, start+48)
        load = impedance(r[ii], kind, FREQ)
        gamma_l = (load-ZC)/(load+ZC)
        p = np.exp(-length[ii, None]*GAMMA)
        h = ZC/(ZC+50)*(1+gamma_l)*p/(1-(50-ZC)/(50+ZC)*gamma_l*p**2)
        hs[ii] = h[:, BINS]
        # Parseval for real OFDM (mirrored spectrum), split I/Q, average 32 pilots.
        scales[ii] = np.sqrt(np.sum(np.abs(h)**2, axis=1)/(4096*32))
    assert np.isfinite(hs).all() and scales.min() > 0
    return hs, scales


def observe(clean, scale, snr, *key):
    norm = stream(4, *key, snr).standard_normal((len(clean), NF, 2))
    noise = norm.view(np.complex128).reshape(clean.shape)
    return clean+noise*(scale*10**(-snr/20))[:, None]


def truth(length, r, kind):
    z, g = ZC[BINS], GAMMA[BINS]
    load = impedance(r, kind, FREQ[BINS])
    t = np.tanh(length[:, None]*g)
    result = z*(load+z*t)/(z+load*t)
    assert np.isfinite(result).all() and result.real.min() > 0
    return result


def development(dev, rep, snr):
    lengths = np.repeat(dev[rep, :, 0], 2)
    r = dev[rep, :, 1:].ravel()
    h = observe(*channel(lengths, r, "R"), snr, 1, rep)
    z = truth(lengths, r, "R")
    n = 2*TRAIN
    return h[:n], z[:n], h[n:], z[n:]


def query(lengths, quantiles, i, j, snr):
    lengths, r = test_design(lengths, quantiles, i, j)
    return observe(*channel(lengths, r, LOAD[j]), snr, 2, i, j)


def score_truth(lengths, quantiles, i, j):
    lengths, r = test_design(lengths, quantiles, i, j)
    return truth(lengths, r, LOAD[j])
