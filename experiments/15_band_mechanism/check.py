"""Check split, recompute key results through the original predictor and inspect neighbours."""
import numpy as np
import csv
from study import out, root, validate, loadmat, distances, TRAIN, held, predict, save
data = loadmat(out/'data.mat',squeeze_me=True)
h,y = validate(data)
old = list(csv.DictReader((root/'datasets/healthy/v2_3600_32sym/samples.csv').open()))
for field in ('length_m','noise_seed'):
    assert not np.intersect1d(data[field],[float(r[field]) for r in old]).size
db = 20*np.log10(abs(h))
rms = 10*np.log10((abs(h)**2).mean(1))
print('iterations max and above 2000',data['diagnostics'][:,1].max(),(data['diagnostics'][:,1]>2000).sum())
print('train correlations mean/rms/std/length/load')
print(np.corrcoef(np.array([db.mean(1),rms,db.std(1),data['length_m'],data['load_ohm']])[:,TRAIN]))
print('orders',np.unique(db.reshape(690,4,-1).mean(2).argsort(1),axis=0,return_counts=True))
params = {r['model']:r for r in csv.DictReader((out/'locked.csv').open())}
loss = np.load(out/'loss.npz')
checks = []
for key,d in distances(h,data['features']):
    if key not in ('A','E_50','P42_50','G_50','R_50','C_50','U42_50','V_50','M_50','X_50','N_50','B_50','Q_50','E_100'):
        continue
    row = params[key]
    k = np.exp(-d/(2*float(row['width'])**2))
    p = predict(k[TRAIN],k[held],y[TRAIN],float(row['lam']))
    err = (abs(p-y[held])**2).reshape(2,45,-1).mean(2)
    np.testing.assert_allclose(err,loss[key],rtol=1e-7,atol=1e-8)
    for region,ix in zip(('in','out'),np.split(held,2)):
        near = d[ix].argmin(1)
        checks.append(dict(model=key,region=region,**{f:abs(data[f][ix]-data[f][near]).mean() for f in ('length_m','load_ohm')}))
save('neighbors',checks)
print('Checked',len(checks),'model-region combinations')
