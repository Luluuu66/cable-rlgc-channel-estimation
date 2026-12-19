"""Cross-check the endpoint via an uncentered kernel and a free intercept."""
import csv
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.io import loadmat

root = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
from src.training import mixed
from src.data.preprocessing import normalize
from src.features.statistical import band_stats

d = root/"datasets/healthy/v2_1200_32sym"
out = root/"results/12_learning_curve/extended"
with (d/"samples.csv").open() as f:
    rows = list(csv.DictReader(f))
tags = np.array([r["split"] for r in rows])
train,valid = [np.flatnonzero(tags==t) for t in ("train","validation")]
ids = np.r_[train,valid]
y = loadmat(d/"labels.mat")["Z_in"].T
h = np.vstack([loadmat(d/f"data_{s:02d}.mat")["H"].T[ids] for s in mixed.S])
ti,vi = [np.concatenate([i+len(ids)*j for j in range(7)]) for i in
         (np.arange(len(train)),np.arange(len(train),len(ids)))]
bands = band_stats(20*np.log10(np.maximum(abs(h),1e-12)))
x = np.c_[normalize(np.c_[h.real,h.imag],ti),normalize(bands,ti)]/np.sqrt(2)
del h
def kernel(i):
    return np.exp(-mixed.dist(x,i,ti)/8)
k = np.empty((len(ti),len(ti)),order="F")
for j in range(0,len(ti),256):
    k[j:j+256] = kernel(ti[j:j+256])
np.fill_diagonal(k,1+1e-6)
factor = cho_factor(k,overwrite_a=True,check_finite=False)
# Enforce sum(alpha)=0 using a Schur complement for the intercept.
u = cho_solve(factor,np.ones(len(ti)),check_finite=False)
rhs = np.tile(np.eye(len(train)),(7,1))
bias = (u @ rhs)/u.sum()
rhs -= bias
alpha = cho_solve(factor,rhs.T.copy(order="C").T,overwrite_b=True,check_finite=False)
del k,factor,rhs
pred = (kernel(vi) @ alpha + bias) @ y[train]
err = abs(pred.reshape(7,90,928)-y[valid])**2
loss = err.reshape(7,45,2,928).mean((2,3))
ref = np.load(out/"loss_510.npy")[0]
print("Independent endpoint RMSE",np.sqrt(loss.mean()),"max MSE delta",abs(loss-ref).max())
np.testing.assert_allclose(loss,ref,rtol=1e-6,atol=1e-9)

