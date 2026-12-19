"""Sealed inference by cell; replay regenerates complete spectra from compact records."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

import simulation as s
from models import FIXED, Regression
from prepare import OUT, hashes


def locked(out):
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    meta = json.loads((out/"locked.json").read_text())
    assert meta["source"] == hashes() and meta["seed"] == s.SEED
    for file, value in meta["files"].items():
        assert s.sha(out/file) == value, file
    with np.load(out/"design.npz") as data:
        design = tuple(data[k] for k in ("dev", "lengths", "quantiles"))
    for a, b in zip(design, s.design()):
        np.testing.assert_array_equal(a, b)
    return design, meta["params"]


def model(dev, rep, snr):
    h, z, _, _ = s.development(dev, rep, snr)
    return Regression(h, z)


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view("u1")).hexdigest()


def score(z, pred):
    # Shape: protocols, methods, independent test groups, load pair.
    return np.stack([np.mean(abs(y-z)**2, axis=1).reshape(s.BLOCKS, 2)
                     for methods in pred for y in methods]).reshape(2, 3, s.BLOCKS, 2)


def shard(rep, snr):
    return f"fit{rep+1}_snr{snr:02}.npz"


def batch(out, design, params, rep, si, fixed):
    dev, lengths, q = design
    snr = s.SNR[si]
    matched = model(dev, rep, snr) if snr != 20 else fixed
    shape = (len(s.LENGTH), len(s.LOAD), 2, 3, s.BLOCKS, 2)
    errors = np.full(shape, np.nan)
    sample = np.empty(shape, np.complex64)
    checks = np.empty(shape[:4], "S64")
    noise, sq_ratio, n = 0., 0., 0
    extra = {}
    if snr == 20:
        extra["rotation"] = np.full((5, 2, s.BLOCKS, 2), np.nan)
    for i in range(len(s.LENGTH)):
        for j in range(len(s.LOAD)):
            ll, rr = s.test_design(lengths, q, i, j)
            clean, scale = s.channel(ll, rr, s.LOAD[j])
            h = s.observe(clean, scale, snr, 2, i, j)
            e = (h-clean)/(scale*10**(-snr/20))[:, None]
            noise += np.sum(abs(e)**2)/2
            sq_ratio += np.sum(e.real*e.imag)
            n += e.size
            # Neither estimator receives the test design or the simulated labels.
            pred = (fixed.compare(h, (FIXED, FIXED)), matched.compare(h, params[rep][si]))
            if snr == 20 and j == 0:
                rot = fixed.predict(h, [(1, FIXED), (-2, FIXED)])
            for u, methods in enumerate(pred):
                for k, value in enumerate(methods):
                    checks[i, j, u, k] = digest(value)
                    sample[i, j, u, k] = value[:, 0].reshape(s.BLOCKS, 2)
            z = s.score_truth(lengths, q, i, j)
            errors[i, j] = score(z, pred)
            if snr == 20 and j == 0:
                for k in range(2):
                    extra["rotation"][i, k] = np.mean(abs(rot[k]-z)**2, axis=1).reshape(s.BLOCKS, 2)
                if i == 3:
                    # Preserve all 928 complex predictions for the primary replication.
                    extra["C1_spectra"] = np.array(pred[0], np.complex64)
            del pred, clean, h, z, e
    assert np.isfinite(errors).all() and np.isfinite(sample).all()
    assert abs(noise/n-1) < 6/np.sqrt(n) and abs(sq_ratio/n) < 6/np.sqrt(n)
    if snr == 20:
        assert np.isfinite(extra["rotation"]).all()
    tmp = out/(shard(rep, snr)+".partial")
    with tmp.open("wb") as f:
        np.savez(f, mse=errors, bin_1MHz=sample, sha256=checks,
                 standardized_power=noise/n, iq_cross=sq_ratio/n, **extra)
    tmp.replace(out/shard(rep, snr))


def run(out):
    design, params = locked(out)
    mark = out/"inference.json"
    identity = {"choices": s.sha(out/"locked.json"), "run": s.sha(Path(__file__)),
                "evaluate": s.sha(s.HERE/"evaluate.py")}
    if not mark.exists():
        with mark.open("x") as fp:
            json.dump(identity, fp, indent=2)
    assert json.loads(mark.read_text()) == identity, "Protocol or parameters changed"
    start = time.perf_counter()
    for rep in range(s.REPS):
        fixed = model(design[0], rep, 20)
        for si, snr in enumerate(s.SNR):
            name = shard(rep, snr)
            if not (out/name).exists():
                batch(out, design, params, rep, si, fixed)
                print(f"Complete {name} elapsed {time.perf_counter()-start:.1f} s", flush=True)
        del fixed
    records = {shard(r, snr): s.sha(out/shard(r, snr))
               for r in range(s.REPS) for snr in s.SNR}
    done = out/"complete.json"
    if done.exists():
        assert records == json.loads(done.read_text())
    else:
        with done.open("x") as fp:
            json.dump(records, fp, indent=2)
    print("Prediction shards sealed.", flush=True)


def replay(out, rep, snr, lo, kind, arm, dest):
    (dev, lengths, q), params = locked(out)
    i, j = [a for a, b in s.LENGTH].index(lo), s.LOAD.index(kind)
    si, ai = s.SNR.index(snr), s.ARM.index(arm)
    h = s.query(lengths, q, i, j, snr)
    reg = model(dev, rep, snr if ai else 20)
    pred = reg.compare(h, params[rep][si] if ai else (FIXED, FIXED))
    z = s.score_truth(lengths, q, i, j)
    with np.load(out/shard(rep, snr)) as record:
        for k, value in enumerate(pred):
            assert digest(value) == record["sha256"][i, j, ai, k].decode(), s.METHOD[k]
            np.testing.assert_allclose(np.mean(abs(value-z)**2, axis=1),
                                       record['mse'][i, j, ai, k].ravel(), rtol=1e-10)
    ll, rr = s.test_design(lengths, q, i, j)
    with dest.open("xb") as fp:
        np.savez(fp, H=h, Z=z, freq_hz=s.FREQ[s.BINS], length_m=ll, resistance_ohm=rr,
                 snr=snr, fit=rep+1, protocol=arm, load=kind, **dict(zip(s.METHOD, pred)))
    print("Verified and exported", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--replay", type=Path, help="New .npz destination for one cell")
    parser.add_argument("--fit", type=int, choices=range(1, s.REPS+1), default=1)
    parser.add_argument("--snr", type=int, choices=s.SNR, default=20)
    parser.add_argument("--lower", type=int, choices=[a for a,b in s.LENGTH], default=900)
    parser.add_argument("--load", choices=s.LOAD, default="R")
    parser.add_argument("--arm", choices=s.ARM, default="fixed20")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.replay:
            replay(args.out, args.fit-1, args.snr, args.lower, args.load, args.arm, args.replay)
        else:
            run(args.out)
