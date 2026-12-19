"""Transmission-line diagnostics. Use no test labels in the nonlinear fit."""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import paths
from src.data.frequency import PILOT_HZ, OUTPUT_ROWS, check_generalization_grid

out = paths.result("11_generalization/diagnosis")
cfg = paths.config("generalization")
names = ("control", "short", "RC")
snrs = paths.DATASET["snr_db"]
sweep = paths.ROOT / "results/matlab/cable_parameters/health_v1_v2/v2_rlgc.csv"
freq, r, l, g, c = np.loadtxt(sweep, delimiter=",", skiprows=1).T
f = PILOT_HZ
indices = np.searchsorted(freq, f)
np.testing.assert_array_equal(freq[indices], f)
omega = 2j * np.pi * f
series = r[indices] + omega * l[indices]
gamma = np.sqrt(series * (g[indices] + omega * c[indices]))
zc = series / gamma
source = (50 - zc) / (50 + zc)
transfer = zc / (50 + zc)
ratio = cfg["reference_hz"] / f
rows = OUTPUT_ROWS


def save(name, records):
    with (out / (name + ".csv")).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def line(length, resistance, x):
    prop = np.exp(-length[:, None] * gamma)
    load = resistance[:, None] - 1j * x * ratio
    rho = (load - zc) / (load + zc)
    q = rho * prop ** 2
    h = transfer * (1 + rho) * prop / (1 - source * q)
    return h, zc * (1 + q) / (1 - q), rho, q


def read(name):
    d = loadmat(paths.PROCESSED / ("generalization/" + name + ".mat"), squeeze_me=True)
    check_generalization_grid(d)
    np.testing.assert_array_equal(d["snrs"], snrs)
    x = cfg["reactance_ohm"] if name == "RC" else 0
    h, z, rho, q = line(d["len"], d["R"], x)
    np.testing.assert_allclose(z[:, rows], d["Z"].T, atol=1e-9, rtol=0)
    return d, h, z[:, rows], rho[:, rows], q[:, rows]


def rms(x):
    return np.sqrt(np.mean(abs(x) ** 2))


def invert(observed):
    # Coarse search using just the direct wave; refine with all reflections.
    b, t, s, a, v = [arr[rows] for arr in (zc, transfer, source, gamma, ratio)]
    grid = np.arange(300, 1201, 1)
    templates = t * np.exp(-grid[:, None] * a)
    templates /= np.linalg.norm(templates, axis=1, keepdims=True)
    init = grid[np.argmax((observed @ templates.conj().T).real, axis=1)]

    def response(params):
        length, R, X = params
        p = np.exp(-a * length)
        load = R - 1j * X * v
        rho = (load - b) / (load + b)
        den = 1 - s * rho * p ** 2
        h = t * (1 + rho) * p / den
        dr = t * p * (1 + s * p ** 2) / den ** 2 * 2 * b / (load + b) ** 2
        dl = -a * h * (2 / den - 1)
        jac = np.column_stack([dl, dr, -1j * v * dr])
        q = rho * p ** 2
        return h, np.vstack([jac.real, jac.imag]), b * (1 + q) / (1 - q)

    def residual(params):
        nonlocal last_params, last_response
        last_params = params.copy()
        last_response = response(params)
        e = last_response[0] - obs
        return np.r_[e.real, e.imag]

    def jacobian(params):
        if last_params is not None and np.array_equal(params, last_params):
            return last_response[1]
        return response(params)[1]

    predictions, pars = [], []
    for obs, length in zip(observed, init):
        last_params, last_response = None, None
        sol = least_squares(
            residual,
            [length, 50, 0],
            jac=jacobian,
            bounds=([300, 5, -100], [1200, 200, 100]),
            x_scale="jac",
        )
        if not sol.success:
            raise RuntimeError(f"Physical inversion failed at row {len(pars)}. {sol.message}")
        predictions.append(response(sol.x)[2])
        pars.append(sol.x)
    return np.array(predictions), np.array(pars)


def main():
    physical, fits = [], []
    _, _, base, _, q0 = read("control")
    for name in names:
        d, h, z, rho, q = read(name)
        pred = np.load(out.parent / (name + ".npz"))["pred"]
        # Keep only the magnitude or phase change in the returning wave.
        mag = abs(q) * np.exp(1j * np.angle(q0))
        phase = abs(q0) * np.exp(1j * np.angle(q))
        zin = lambda u: zc[rows] * (1 + u) / (1 - u)
        for label, sl in [
            ("all", slice(None)),
            ("B1", slice(232)),
            ("B2-4", slice(232, None)),
        ]:
            e = abs(pred - z) ** 2
            physical.append(
                dict(
                    case=name,
                    band=label,
                    load_reflection=rms(rho[:, sl]),
                    roundtrip_gain=rms(
                        np.exp(-2 * d["len"][:, None] * gamma[rows][sl])
                    ),
                    input_reflection=rms(q[:, sl]),
                    deviation_zc=rms(z[:, sl] - zc[rows][sl]),
                    delta_true=rms((z - base)[:, sl]),
                    mag_only=rms((zin(mag) - base)[:, sl]),
                    phase_only=rms((zin(phase) - base)[:, sl]),
                    rmse=rms(pred[..., sl] - z[:, sl]),
                    share=e[..., sl].sum() / e.sum(),
                )
            )
        observed = np.concatenate([d["H"].T, h[None, :, rows]])
        estimates, params = invert(observed.reshape(-1, len(rows)))
        estimates = estimates.reshape(observed.shape)
        params = params.reshape(len(observed), -1, 3)
        np.savez(out / (name + "_inverse.npz"), pred=estimates, params=params)
        for j, s in enumerate(snrs + ["clean"]):
            fits.append(
                dict(
                    case=name,
                    snr=s,
                    rmse=rms(estimates[j] - z),
                    length_mae=np.mean(abs(params[j, :, 0] - d["len"])),
                    R_mae=np.mean(abs(params[j, :, 1] - d["R"])),
                    X_mae=np.mean(
                        abs(params[j, :, 2] + d["X"][f == cfg["reference_hz"]])
                    ),
                )
            )
        print(name, fits[-1], flush=True)
    save("physics", physical)
    save("inverse", fits)


if __name__ == "__main__":
    main()
