"""Apply the same bootstrap indices to all paired comparisons."""
import csv
import numpy as np
from study import out, save

loss = dict(np.load(out/'loss.npz'))
params = {r['model']:r for r in csv.DictReader((out/'locked.csv').open())}
for key in sorted({k.split('_')[0] for k in params if k!='A'}):
    options = ['A']+[f'{key}_{p}' for p in (25,50,75,100)]
    best = min(options,key=lambda k:float(params[k]['val']))
    loss[key+'_opt'] = loss[best]
    params[key+'_opt'] = params[best]
for family in ('P','U'):
    for prefix in ('','fixed_'):
        for eta in ['25','50','75','100']+([] if prefix else ['opt']):
            loss[f'{prefix}{family}_{eta}'] = np.mean(
                [loss[f'{prefix}{family}{s}_{eta}'] for s in range(42,62)],0)
draws = np.random.default_rng(3314).integers(45,size=(10000,45))
def scores(x):
    return np.sqrt(x.mean(-1))

summary, rows = [], []
for k,x in loss.items():
    p = params.get(k,{})
    summary.append(dict(model=k,selected=p.get('model'),val=p.get('val'),
                        inside=scores(x)[0],outside=scores(x)[1],
                        worst_in=np.sqrt(x[0].max()),worst_out=np.sqrt(x[1].max())))
def triple(a):
    return np.array([*a,a[1]-a[0]])
def compare(a,b):
    x,y = loss[a],loss[b]
    gain = triple(scores(x)-scores(y))
    boot = triple(scores(x[:,draws])-scores(y[:,draws]))
    loo = triple(np.sqrt((x.sum(1,keepdims=True)-x)/44)-np.sqrt((y.sum(1,keepdims=True)-y)/44))
    for j,reg in enumerate(('in','out','interaction')):
        lo,hi = np.percentile(boot[j],[2.5,97.5])
        rows.append(dict(ref=a,candidate=b,region=reg,gain=gain[j],low=lo,high=hi,
                         wins=int((x[j]>y[j]).sum()) if j<2 else None,
                         loo_min=loo[j].min(),loo_max=loo[j].max()))
for prefix in ('','fixed_'):
    for k in ('A','mean','G_50','P_50','U_50','T_50','N_50','C_50','R_50','D_50',
              'M_50','V_50','B_50','Q_50','X_50','E_100','E_25','E_75'):
        compare(prefix+k if k!='mean' else k,prefix+'E_50')
for k in ('G','P','U','R','C','N','M','V','Q','B','X','D'):
    compare('A',k+'_50')
    compare(k+'_opt','E_opt')
for k in ('E','G','P','U','R','M','C','N'):
    compare('A',k+'_opt')
save('summary',summary)
save('contrasts',rows)

