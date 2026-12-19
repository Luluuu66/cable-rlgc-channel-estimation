"""Healthy-v2 physical diagnostics. No model fitting or test-set scoring."""
from pathlib import Path
import csv
import sys
from scipy.io import loadmat
import numpy as np

root = Path(__file__).resolve().parents[2]
out = root/"results/12_learning_curve/extended3600"
out.mkdir(exist_ok=True,parents=True)
total = int(sys.argv[1])
data = root/f"datasets/healthy/v2_{total}_32sym"
labels = loadmat(data/"labels.mat",squeeze_me=True)
with (data/"samples.csv").open(encoding="utf-8-sig") as fp:
    rows = list(csv.DictReader(fp))
length, load = np.array([[float(r[k]) for r in rows] for k in ("length_m","load_ohm")])
family = labels["family_id"]
va = np.array([i for i,r in enumerate(rows) if r["split"]=="validation"])
tr = np.array([i for i,r in enumerate(rows) if r["split"]=="train"])
assert len(va)==90 and len(tr)==total-180
targets = [153,88,21]
selected = np.flatnonzero(np.isin(family[va],targets))
def write(name,records):
    with (out/f"{name}_{total}.csv").open("w",encoding="utf8",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)

# Same per-frequency RLGC and source impedance as the MATLAB generator.
sweep = root/"results/matlab/cable_parameters/health_v1_v2/v2_rlgc.csv"
f,r,l,g,c = np.loadtxt(sweep, delimiter=",",skiprows=1).T
grid = labels["freq_hz"]
ix = np.searchsorted(f,grid)
np.testing.assert_array_equal(f[ix],grid)
jw = 2j*np.pi*grid
z = r[ix]+jw*l[ix]
gamma = np.sqrt(z*(g[ix]+jw*c[ix]))
zc = z/gamma
source = (50-zc)/(50+zc)
def line(ids):
    p = np.exp(-length[ids,None]*gamma)
    rho = (load[ids,None]-zc)/(load[ids,None]+zc)
    q = rho*p**2
    h = zc/(50+zc)*(1+rho)*p/(1-source*q)
    zin = zc*(1+q)/(1-q)
    np.testing.assert_allclose(zin,labels["Z_in"][:,ids].T,rtol=0,atol=1e-9)
    return h,zin,rho,p,q

h,zin,rho,p,q = line(va)
def rms(x):
    return np.sqrt(np.mean(abs(x)**2,axis=-1))
# Nearest noiseless channel and nearest impedance are diagnostic references only.
dH = np.empty((len(va),len(tr)))
dZ = np.empty_like(dH)
for j in range(0,len(tr),128):
    u,v,*_ = line(tr[j:j+128])
    for k in range(len(va)):
        dH[k,j:j+len(u)] = rms(u-h[k])
        dZ[k,j:j+len(v)] = rms(v-zin[k])
delta = abs(length[va,None]-length[tr])
hmin = dH.min(1)/rms(h)
zmin = dZ.min(1)
lmin = delta.min(1)
def rank(arr,k):
    return int(1+sum(arr>arr[k]))
def b1(x):
    return rms(x[:,:232])
# Partial derivatives at fixed load or length, over the complete grid.
dzdl = -4*zc*gamma*q/(1-q)**2
dzdr = 4*zc**2*p**2/((load[va,None]+zc)**2*(1-q)**2)
b3 = slice(464,696)
metrics=[]
for k,i in enumerate(va):
    nearest = tr[dH[k].argmin()]
    nz = tr[dZ[k].argmin()]
    metrics.append(dict(family=family[i],sample=i+1,length_m=length[i],load_ohm=load[i],
        gamma_load_b1=b1(rho)[k],return_gain_b1=b1(p**2)[k],q_b1=b1(q)[k],
        z_departure_b1=b1(zin-zc)[k],z_departure_full=rms(zin-zc)[k],
        nearest_length_gap_m=lmin[k],length_gap_rank_of45=rank(lmin[::2],k//2),
        nearest_h_family=family[nearest],nearest_h_length_m=length[nearest],nearest_h_load=load[nearest],
        relative_h_gap=hmin[k],h_gap_rank_of90=rank(hmin,k),
        nearest_z_family=family[nz],nearest_z_length_m=length[nz],nearest_z_load=load[nz],
        length_sensitivity=rms(dzdl[k]),resistance_sensitivity=rms(dzdr[k]),
        b3_length_sensitivity=rms(dzdl[k,b3]),b3_resistance_sensitivity=rms(dzdr[k,b3]),
        nearest_z_rmse=zmin[k],z_gap_rank_of90=rank(zmin,k)))
write("physics",metrics)
print(total,"B1",grid[0],grid[231],"median length gap",np.median(lmin),"median q",np.median(b1(q)),
      "median H gap",np.median(hmin),"median Z gap",np.median(zmin))
print("dZ/dL, dZ/dR",rms(dzdl)[selected],rms(dzdr)[selected],"medians",np.median(rms(dzdl)),np.median(rms(dzdr)))
for k in selected:
    v=metrics[k]
    print(v["family"]," ".join(f"{v[key]:.4g}" for key in ("load_ohm","nearest_length_gap_m","nearest_h_family","nearest_h_length_m","nearest_h_load","relative_h_gap","h_gap_rank_of90","nearest_z_rmse","z_gap_rank_of90")))
result = out/f"stage_{total}.npz"
if result.exists():
    stage = np.load(result)
    np.testing.assert_array_equal(va,stage["val_rows"])
    np.testing.assert_array_equal(tr,stage["train"])
    err = abs(stage["residual"])**2
    bands = err.reshape(7,90,4,232).mean((0,3))
    np.testing.assert_allclose(err.reshape(7,45,2,928).mean((2,3)),stage["mse"])
    byload=[]
    for k,i in enumerate(va):
        byload.append(dict(family=family[i],sample=i+1,load_ohm=load[i],rmse=np.sqrt(bands[k].mean()),
            **{f"b{j+1}_rmse":np.sqrt(v) for j,v in enumerate(bands[k])},
            b1_share=bands[k,0]/bands[k].sum(),**{f"snr_{s}":rms(stage["residual"][j,k]) for j,s in enumerate(stage["snr"])}))
    write("load_errors",byload)
    print("Selected per-load RMSE",np.sqrt(bands.mean(1))[selected],"B1 share",(bands[:,0]/bands.sum(1))[selected])
    print("Family RMSE and B1 share")
    for t in targets:
        b=bands[family[va]==t].mean(0)
        print(t,np.sqrt(b.mean()),b[0]/b.sum(),np.sqrt(b))

