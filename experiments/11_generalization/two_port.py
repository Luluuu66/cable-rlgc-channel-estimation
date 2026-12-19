"""Separate effects of length estimation and reference-plane timing at 20 dB."""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.models.classical.two_port import length_estimator, recover_impedance
from src.utils import paths
from src.data.frequency import check_generalization_grid
from physics import f, gamma, zc, rows, snrs, rms


def main():
    source = 50
    freq, g, z = f[rows], gamma[rows], zc[rows]
    estimate = length_estimator(g, z, source)
    scores = []
    for name in ("control", "short", "long", "low", "high", "RL", "RC"):
        d = loadmat(paths.PROCESSED / f"generalization/{name}.mat", squeeze_me=True)
        np.testing.assert_array_equal(d["snrs"], snrs)
        check_generalization_grid(d)
        truth, lengths = d["Z"].T, d["len"]
        # Check the analytic identity on all loads before processing noisy data.
        load = d["R"][:, None] + 1j*d["X"][rows]
        p = np.exp(-lengths[:, None] * g)
        rho = (load-z) / (load+z)
        h0 = z/(source+z)*(1+rho)*p/(1-(source-z)/(source+z)*rho*p**2)
        np.testing.assert_allclose(recover_impedance(h0, lengths, g, z, source), truth,
                                   rtol=0, atol=1e-9)
        h = d["H"].T[snrs.index(20)]
        for delay in (0, -.5, .5, -1, 1):
            # A pure phase ramp on the recorded CFR; no claim of a streaming receiver.
            observed = h * np.exp(-2j*np.pi*freq*delay/64e6)
            inferred = estimate(observed)
            pred = recover_impedance(observed, inferred, g, z, source)
            oracle = recover_impedance(observed, lengths, g, z, source)
            scores.append(dict(case=name, delay_samples=delay,
                               length_mae_m=abs(inferred-lengths).mean(),
                               estimated_length_rmse_ohm=rms(pred-truth),
                               known_length_rmse_ohm=rms(oracle-truth),
                               min_denominator=abs(np.cosh(inferred[:, None]*g)-observed).min()))
    out = paths.result("11_generalization") / "two_port.csv"
    with out.open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=scores[0])
        writer.writeheader()
        writer.writerows(scores)
    print(f"Verified 7 noiseless identities and wrote {len(scores)} timing cases to {out}")


if __name__ == "__main__":
    main()
