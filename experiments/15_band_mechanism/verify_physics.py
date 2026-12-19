"""Recompute propagation factors and oracle affine projection errors without fitting."""
import numpy as np
from study import root, out, loadmat, validate, TRAIN, INNER, OUTER


def propagation(freq):
    path = root / "datasets/reference/01_cable_parameters/results/health_v1_v2/v2_rlgc.csv"
    table = np.loadtxt(path, delimiter=",", skiprows=1)
    f, r, l, g, c = table[np.searchsorted(table[:, 0], freq)].T
    np.testing.assert_allclose(f, freq, rtol=0, atol=1e-6)
    jw = 2j * np.pi * f
    gamma = np.sqrt((r + jw*l) * (g + jw*c))
    for band in np.array_split(gamma, 4):
        # 900 m is the sampling boundary. Excludes the load reflection coefficient.
        factor = np.sqrt(np.mean(np.exp(-4 * 900 * band.real)))
        print("round-trip RMS, mean rad/m", factor, 2 * band.imag.mean())


def oracle(z):
    # All output coordinates share real kernel coefficients. Use truth only for diagnosis.
    x = np.c_[z.real, z.imag]
    x -= x[TRAIN].mean(axis=0)
    _, s, vh = np.linalg.svd(x[TRAIN], full_matrices=False)
    basis = vh[s > s[0] * max(x[TRAIN].shape) * np.finfo(s.dtype).eps]
    for region in (INNER, OUTER):
        residual = x[region] - (x[region] @ basis.T) @ basis
        print("rank, oracle RMSE (ohm)", len(basis), np.linalg.norm(residual)/np.sqrt(z[region].size))


if __name__ == "__main__":
    for path in (root / "datasets/processed/length_pilot.mat", out / "data.mat"):
        data = loadmat(path, squeeze_me=True)
        _, z = validate(data)
        print(path.name)
        oracle(z)
    propagation(data["freq_hz"])
