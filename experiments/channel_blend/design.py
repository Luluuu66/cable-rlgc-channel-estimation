"""Independent sample design for the channel-only blend, reusing physical constants."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEGACY = ROOT/"experiments/phase_transfer"
sys.path.insert(0, str(LEGACY))
import simulation as sim
from models import Regression, FIXED, score_h2
from prepare import check_physics, check_pilot, hashes as expert_hashes

OUT = ROOT/"results/channel_blend/v1"
SEED = 202612190532
REPS, N, NC, B = 5, 210, 45, 180
LENS, LOAD, SNRS = sim.LENGTH, sim.LOAD, sim.SNR
BANDS = 4
SIZE = sim.NF//BANDS
NAMES = tuple(f"{a}-{b}" for a,b in LENS)
METHODS = ("E","P","H2","M","F","Half","Scalar","Strict","Hplus","Perm","Oracle")
REQUIRED = ("E","P","H2")
REFS = REQUIRED+("F",)
sha = sim.sha

def rng(*key):
    return np.random.Generator(np.random.PCG64([SEED,*map(int,key)]))

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view("u1")).hexdigest()

def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def dump(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def design():
    dev = np.empty((REPS,N+NC,3))
    for r in range(REPS):
        g = rng(10,r)
        dev[r,:,0] = g.uniform(500,900,N+NC)
        dev[r,:,1:] = g.random((N+NC,2))
    lengths = np.column_stack([rng(11,i).uniform(a,b,B) for i,(a,b) in enumerate(LENS)])
    q = rng(12).random((B,2))
    return dev, lengths, q

def audit(dev,lengths):
    # Check legacy datasets and also the earlier phase-transfer study.
    values = np.r_[dev[:,:,0].ravel(),lengths.ravel()]
    audit = sim.audit_lengths(dev, lengths)
    hist = []
    old = ROOT/"results/phase_transfer/v1"
    for name in ("development","test"):
        with (old/(name+".csv")).open(encoding="utf-8-sig") as fp:
            hist.extend(float(row["length_m"]) for row in csv.DictReader(fp))
    hist = np.unique(hist)
    assert len(hist) == 2175
    assert not np.intersect1d(np.round(values,9),np.round(hist,9)).size
    assert len(np.unique(np.round(values,9))) == len(values)
    assert (dev[:,:,1:]>=0).all() and (dev[:,:,1:]<1).all()
    return dict(audit,previous_phase_lengths=len(hist),previous_phase_collisions=0)

def save_design(out,dev,ll,q):
    np.savez(out/"design.npz",dev=dev,lengths=ll,quantiles=q)
    rows=[]
    for r,d in enumerate(dev):
        for k,(length,u,v) in enumerate(d):
            rows.append(dict(fit=r+1, family=k+1, usage="base" if k<N else "calibration",
                             length_m=length,quantile1=u,quantile2=v))
    write_csv(out/"development.csv",rows)
    rows = []
    for i,name in enumerate(NAMES):
        for j,load in enumerate(LOAD):
            _,rs = sim.test_design(ll,q,i,j)
            for k,(x,y) in enumerate(rs.reshape(-1,2)):
                rows.append(dict(block=k+1, band=name, load=load,length_m=ll[k,i],
                                 R1_ohm=x,R2_ohm=y))
    write_csv(out/"test.csv", rows)

def observe(clean,scale,snr,*key):
    g=rng(13,*key,snr)
    w=g.standard_normal((*clean.shape,2)).view(np.complex128).reshape(clean.shape)
    h = clean+w*(scale*10**(-snr/20))[:,None]
    assert np.isfinite(h).all()
    return h

def base_data(d,r):
    lengths=np.repeat(d[:N,0],2)
    rr=25+75*d[:N,1:].ravel()
    return (observe(*sim.channel(lengths,rr,"R"),20,0,r),sim.truth(lengths,rr,"R"))

def calibration(d,r):
    chunks,labels=[],[]
    for j,kind in enumerate(LOAD):
        lens,rs=sim.test_design(d[N:,[0]],d[N:,1:],0,j)
        clean,scale=sim.channel(lens,rs,kind)
        z=sim.truth(lens,rs,kind)
        for snr in SNRS:
            chunks.append(observe(clean,scale,snr,1,r,j))
            labels.append(z)
    return np.vstack(chunks),np.vstack(labels)

def measurement(ll,q,i,j,snr):
    length,rs=sim.test_design(ll,q,i,j)
    clean,scale=sim.channel(length,rs,LOAD[j])
    return observe(clean,scale,snr,2,i,j),clean,scale

def labels(ll,q,i,j):
    return sim.score_truth(ll,q,i,j)

def fingerprints():
    deps=expert_hashes()
    for name in ("protocol.md","design.py","blend.py","fit.py","run.py","evaluate.py"):
        deps[(HERE/name).relative_to(ROOT).as_posix()]=sha(HERE/name)
    return deps

def frozen(out):
    if not __debug__:
        raise ValueError("Assertions required")
    record=read(out/"locked.json")
    assert record["inputs"]==fingerprints() and record["seed"]==SEED
    for k,v in record["files"].items():
        assert sha(out/k)==v,k
    with np.load(out/"design.npz") as f:
        arrays=tuple(f[k] for k in ("dev","lengths","quantiles"))
    for a,b in zip(arrays,design()):
        np.testing.assert_array_equal(a,b)
    return arrays
