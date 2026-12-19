"""Paired comparisons on complete, sealed observations only."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

import simulation as s
from prepare import OUT
from run import locked, shard

OOD = (0, 3, 4)
LI = tuple(range(len(s.LENGTH)))
JI = tuple(range(len(s.LOAD)))
SI = tuple(range(len(s.SNR)))
BAND = [f"{a}-{b}" for a,b in s.LENGTH]
REF = ("E", "H2")


def write(file, rows):
    with file.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def family_losses(out):
    """Reps, SNR, length, load, protocol, method, paired block. Average both loads."""
    locked(out)
    state = json.loads((out/"inference.json").read_text())
    assert state["choices"] == s.sha(out/"locked.json")
    assert state["run"] == s.sha(s.HERE/"run.py")
    assert state["evaluate"] == s.sha(Path(__file__))
    files = json.loads((out/"complete.json").read_text())
    assert len(files) == s.REPS*len(SI)
    errors = np.full((s.REPS, len(SI), 5, 5, 2, 3, s.BLOCKS), np.nan)
    rotation = np.full((s.REPS, 5, 2, s.BLOCKS), np.nan)
    for rep in range(s.REPS):
        for si, snr in enumerate(s.SNR):
            name = shard(rep, snr)
            assert files[name] == s.sha(out/name)
            with np.load(out/name) as part:
                assert (part["mse"] >= 0).all()
                errors[rep, si] = part["mse"].mean(-1)
                if snr == 20:
                    rotation[rep] = part["rotation"].mean(-1)
    assert np.isfinite(errors).all() and np.isfinite(rotation).all()
    return errors, rotation


def selections():
    yield "C1", (3,), (0,), (s.SNR.index(20),)
    yield "C2", OOD, JI, SI
    yield "outside_R", OOD, (0,), SI
    yield "inside_all", (1, 2), JI, SI
    yield "all", LI, JI, SI
    for i in LI:
        yield "length_"+BAND[i], (i,), JI, SI
        yield "R_"+BAND[i], (i,), (0,), SI
    for j, kind in enumerate(s.LOAD):
        yield "outside_"+kind+"_load", OOD, (j,), SI
        for si, level in enumerate(s.SNR):
            yield f"outside_{kind}_{level}dB", OOD, (j,), (si,)
    for si, level in enumerate(s.SNR):
        yield f"outside_{level}dB", OOD, JI, (si,)


def summaries(out):
    errs, rot = family_losses(out)
    draws = s.stream(6).integers(s.BLOCKS, size=(10000, s.BLOCKS))
    counts = np.stack([np.bincount(d, minlength=s.BLOCKS) for d in draws])/s.BLOCKS
    tables, cells, fits, rotations = [], [], [], []

    def statistics(row, loss):
        # loss[fit, method, independent test block]. Pool MSE, never predictions.
        pooled = loss.mean(0)
        point = np.sqrt(pooled.mean(1))
        boot = np.sqrt(counts@pooled.T)
        by_fit = np.sqrt(loss.mean(-1))
        for k, name in enumerate(s.METHOD):
            row[name] = point[k]
            row["p95_"+name] = np.quantile(np.sqrt(pooled[k]), .95)
        for name, k in zip(REF, [0, 2]):
            delta = boot[:, k]-boot[:, 1]
            marginal = np.quantile(delta, [.025, .975])
            row["gain_"+name] = point[k]-point[1]
            row["lo_"+name], row["hi_"+name] = marginal
            row["wins_"+name] = int(np.sum(pooled[k] > pooled[1]))
            changes = by_fit[:, k]-by_fit[:, 1]
            row["fit_wins_"+name] = int(np.sum(changes > 0))
            row["min_gain_"+name], row["max_gain_"+name] = changes.min(), changes.max()
            if row.get("group") in ("C1", "C2") and row["arm"] == "fixed20":
                row["adjusted_lo_"+name], row["adjusted_hi_"+name] = np.quantile(
                    delta, [.00625, .99375])
            elif "group" in row:
                row["adjusted_lo_"+name], row["adjusted_hi_"+name] = "", ""
        return row

    for u, arm in enumerate(s.ARM):
        for label, ii, jj, ss in selections():
            group = errs[:, :, :, :, u].take(ss, axis=1).take(ii, axis=2).take(jj, axis=3)
            loss = group.mean((1, 2, 3))
            row = {"arm": arm, "group": label, "cells": len(ii)*len(jj)*len(ss)}
            tables.append(statistics(row, loss))
            for rep, v in enumerate(np.sqrt(loss.mean(-1))):
                fits.append(dict(arm=arm, group=label, fit=rep+1, E=v[0], P=v[1], H2=v[2]))
        for i in LI:
            for j in JI:
                for si, snr in enumerate(s.SNR):
                    row = dict(arm=arm, length=BAND[i], load=s.LOAD[j], snr=snr)
                    cells.append(statistics(row, errs[:, si, i, j, u]))
    for i in LI:
        nominal = errs[:, s.SNR.index(20), i, 0, 0].mean((0, 2))
        extra = rot[:, i].mean((0, 2))
        rotations.append(dict(length=BAND[i], k0=np.sqrt(nominal[0]), k1=np.sqrt(extra[0]),
                              k2=np.sqrt(nominal[1]), k_minus2=np.sqrt(extra[1]),
                              H2=np.sqrt(nominal[2])))
    for name, data in [("summary", tables), ("cells", cells), ("fits", fits), ("rotation", rotations)]:
        write(out/f"{name}.csv", data)
    for r in tables:
        if r["group"] in ("C1", "C2", "outside_R", "inside_all"):
            print(r)
    print("Done", len(cells), "cells,", len(fits), "group-fit scores")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        summaries(Path(sys.argv[1]) if len(sys.argv)>1 else OUT)
