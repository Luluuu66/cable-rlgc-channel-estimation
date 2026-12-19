"""Verify the generator and baselines, select on fresh development data, seal choices."""
import csv
import json
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.io import loadmat
from threadpoolctl import threadpool_limits

import simulation as sim
from models import FIXED, GRID, Regression
from src.models.classical.lssvm import predict

OUT = sim.ROOT/"results/phase_transfer/v1"
LOCKFILES = [sim.HERE/name for name in ("protocol.md", "simulation.py", "models.py", "prepare.py")]
LOCKFILES += [sim.V2, GRID, sim.ROOT/"src/features/statistical.py",
              sim.ROOT/"src/data/preprocessing.py", sim.ROOT/"src/models/classical/lssvm.py"]


def hashes():
    return {str(p.relative_to(sim.ROOT).as_posix()): sim.sha(p) for p in LOCKFILES}


def check_physics():
    rng = sim.stream(5)
    worst_h = worst_z = 0.
    ratios = []
    for i, kind in enumerate(sim.LOAD):
        size = 32
        length = rng.uniform(400, 1100, size)
        r = rng.uniform(15, 110, size)
        z = sim.ZC
        a = np.cosh(length[:, None]*sim.GAMMA)
        s = np.sinh(length[:, None]*sim.GAMMA)
        load = sim.impedance(r, kind, sim.FREQ)
        h = 1/(a+z*s/load+50*(s/z+a/load))
        zin = (a*load+z*s)/(s/z*load+a)
        clean, scale = sim.channel(length, r, kind)
        worst_h = max(worst_h, abs(h[:, sim.BINS]-clean).max())
        worst_z = max(worst_z, abs(zin[:, sim.BINS]-sim.truth(length, r, kind)).max())
        # Real time-domain OFDM, independent noise and explicit FFT/LS.
        n = 4096
        pilots = (2*rng.integers(0, 2, (32, len(sim.FREQ), 2))-1)/np.sqrt(2)
        pilots = pilots[:, :, 0]+1j*pilots[:, :, 1]
        spec = np.zeros((32, n//2+1), complex)
        active = slice(64, 1921)
        spec[:, active] = pilots
        samples = np.fft.irfft(spec, n=n)
        for row in range(size):
            received = np.fft.rfft(samples)
            received[:, active] *= h[row]
            y = np.fft.irfft(received, n=n)
            power = np.mean(y**2)
            np.testing.assert_allclose(power*n/(2*32), scale[row]**2, rtol=1e-11, atol=0)
            snr = sim.SNR[row % 7]
            w = rng.standard_normal(y.shape)*np.sqrt(power*10**(-snr/10))
            raw = np.fft.rfft(y+w)[:, active]/pilots
            delta = raw.mean(0)[sim.BINS]-clean[row]
            ratios.append(np.mean(abs(delta)**2)/(2*scale[row]**2*10**(-snr/10)))
    assert worst_h < 1e-11 and worst_z < 1e-9
    # 148480 independent exponential noise powers, five standard errors.
    assert abs(np.mean(ratios)-1) < 5/np.sqrt(len(ratios)*sim.NF)
    return dict(max_H=float(worst_h), max_Z=float(worst_z),
                full_fft_cases=len(ratios), measured_over_expected=float(np.mean(ratios)))


def check_pilot():
    """Use development evidence from the old experiment only for regression checks."""
    path = sim.ROOT/"datasets/processed/length_pilot.mat"
    if not path.exists():
        return {"status": "old data unavailable, use analytical tests"}
    old = loadmat(path, squeeze_me=True)
    np.testing.assert_array_equal(old['freq_hz'], sim.FREQ[sim.BINS])
    np.testing.assert_allclose(sim.truth(old['length_m'], old['load_ohm'], "R"),
                               old['Z'].T, rtol=0, atol=1e-9)
    h, z = old["H"].T, old["Z"].T
    train = Regression(h[:420], z[:420])
    pred = train.compare(h[510:], (FIXED, FIXED))
    replay = np.array([np.sqrt(np.mean(abs(a-z[510:]).reshape(2, -1)**2, axis=1))
                       for a in pred])
    np.testing.assert_allclose(replay, [[1.59044454, 4.30137268], [.40411298, 1.03804637],
                                        [1.614506, 1.418541]], atol=1e-6, rtol=0)
    archive = sim.ROOT/"results/13_length_pilot/predictions.npz"
    if archive.exists():
        with np.load(archive) as p:
            np.testing.assert_allclose(pred[0], p["E"], rtol=0, atol=1e-6)
    return dict(status="passed", E_P_H2=replay.tolist())


def do_prepare(out):
    if not __debug__:
        raise RuntimeError("Run without -O")
    out.mkdir(parents=True, exist_ok=True)
    if (out/"locked.json").exists() or (out/"inference.json").exists():
        raise FileExistsError("Use a fresh destination")
    fingerprint = hashes()
    dev, lengths, quantiles = sim.design()
    audit = dict(physics=check_physics(), pilot=check_pilot(),
                 design=sim.audit_lengths(dev, lengths))
    print(json.dumps(audit), flush=True)
    np.savez(out/"design.npz", dev=dev, lengths=lengths, quantiles=quantiles)
    with (out/"development.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["fit", "family", "split", "length_m", "R1_ohm", "R2_ohm"])
        for rep, rows in enumerate(dev):
            for pos, row in enumerate(rows):
                writer.writerow([rep+1, pos+1, "train" if pos < sim.TRAIN else "validation", *row])
    with (out/"test.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["block", "length_bin", "load", "length_m", "R1_ohm", "R2_ohm"])
        for i, (a, b) in enumerate(sim.LENGTH):
            for j, kind in enumerate(sim.LOAD):
                ll, rr = sim.test_design(lengths, quantiles, i, j)
                for k, row in enumerate(rr.reshape(-1, 2)):
                    writer.writerow([k+1, f"{a}-{b}", kind, ll[2*k], *row])
    params = []
    with (out/"grid.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, ["fit", "snr", "k", "width", "lam", "rmse"])
        w.writeheader()
        for rep in range(sim.REPS):
            params.append([])
            for snr in sim.SNR:
                h, z, v, zv = sim.development(dev, rep, snr)
                reg = Regression(h, z)
                choices, trials = reg.select(v, zv)
                params[-1].append(choices)
                for row in trials:
                    w.writerow(dict(fit=rep+1, snr=snr, **row))
                del reg
                f.flush()
                print("Fit", rep+1, snr, "dB", choices, flush=True)
    if hashes() != fingerprint:
        raise RuntimeError("Source changed during selection")
    meta = dict(seed=sim.SEED, python=platform.python_version(), numpy=np.__version__,
                scipy=scipy.__version__, source=fingerprint, audit=audit, params=params,
                files={p.name: sim.sha(p) for p in out.iterdir() if p.is_file()})
    with (out/"locked.json").open("x", encoding="utf8") as fp:
        json.dump(meta, fp, indent=2)
    print("Locked", sim.sha(out/"locked.json"), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        do_prepare(Path(sys.argv[1]) if len(sys.argv)>1 else OUT)
