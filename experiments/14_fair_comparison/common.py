from pathlib import Path
import csv,json,sys,time,hashlib
import numpy as np
from scipy.io import loadmat
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.features.statistical import band_stats
SRC=ROOT/"datasets/healthy/v2_3600_32sym"
OUT=ROOT/"results/14_fair_comparison"
CACHE=Path("D:/cable_fair_3600_local")
MAIN=OUT
REPLICA='--replica' in sys.argv
if REPLICA:
    sys.argv.remove('--replica')
    OUT=MAIN/'replica'
    assert OUT.is_dir()
PRED=CACHE/'replica' if REPLICA else CACHE
SNR=np.arange(0,31,5)
CORE=['A','D','E','H_db']
EXTRA=['B','C','F','db','complex','H_complex','short','full','S','G','P']
MODELS=['LS128','RF','XGB','LGB']
N=23940
NV=630
with (SRC/'samples.csv').open(encoding="utf-8-sig") as fp:
    rows=list(csv.DictReader(fp))
split=json.loads((SRC/'split.json').read_text())['assignments']
tags=np.array([r['split'] for r in rows])
tr,va,te=[np.where(tags==s)[0] for s in ('train','validation','test')]
assert (len(tr),len(va),len(te))==(3420,90,90)
fam=np.array([int(r['family_id']) for r in rows])
assert np.array_equal(fam,np.repeat(np.arange(1,1801),2))
assert [r["family_id"] for r in split]==list(range(1,1801))
assert tags.tolist()==[r["split"] for r in split for _ in (0,1)]
assert len(set(float(r['length_m']) for r in rows))==1800
lab=loadmat(SRC/"labels.mat",squeeze_me=True)
np.testing.assert_array_equal(lab['family_id'],fam)
np.testing.assert_array_equal(lab['sample_id'],np.arange(1,3601))
np.testing.assert_array_equal(lab['freq_hz'],np.arange(64,1920,2)*15625)
yy=lab['Z_in'].T
y=yy[tr]
vtruth=np.tile(yy[va],(7,1))
def real(z):
    return np.concatenate([z.real,z.imag],axis=-1)
def comp(z):
    return z[...,:928]+1j*z[...,928:]
def save(k,x):
    if REPLICA: assert k.startswith('blind_')
    np.save((PRED if k.startswith('blind_') else CACHE)/(k+'.npy'),x)
def get(k):
    return np.load((PRED if k.startswith('blind_') else CACHE)/(k+'.npy'),mmap_mode='r')
def rmse(p,t=vtruth):
    return float(np.sqrt(np.mean(abs(p-t)**2)))
def blocks(raw,db):
    perm=np.random.default_rng(42).permutation(928)
    return dict(A=raw,S=band_stats(db),G=np.c_[db.mean(1),db.std(1)],P=band_stats(db[:,perm]))
def fit_pca(z,num,name):
    mu=z[:N].mean(0)
    u=z[:N]-mu
    eig,vec=np.linalg.eigh(u.T@u)
    basis=vec[:,-num:][:,::-1].T
    print(name,eig[-num:].sum()/eig.sum(),flush=True)
    save('pca_'+name,basis);save('mu_'+name,mu)
    return (z-mu)@basis.T
def normalize(z,k,fit):
    if fit:
        scale=np.stack([z[:N].mean(0),z[:N].std(0)])
        save('scale_'+k,scale)
    mu,sd=get('scale_'+k)
    return (z-mu)/np.where(sd>0,sd,1)/np.sqrt(z.shape[1])
def prepare(blind=False):
    pref='blind_' if blind else ''
    h=[]; seeds=[]
    for s in SNR:
        d=loadmat(OUT/f'blind_{s:02d}.mat' if blind else SRC/f'data_{s:02d}.mat',squeeze_me=True)
        assert d['snr']==s
        np.testing.assert_array_equal(d['freq_hz'],lab['freq_hz'])
        if not blind:
            for k in ('family_id','sample_id'): np.testing.assert_array_equal(d[k],lab[k])
            assert max(abs(d['measured']-s))<.1
            np.testing.assert_array_equal(d['noise_seed'],[int(r['noise_seed'])+(s-20)//5*1000 for r in rows])
            seeds.extend(d['noise_seed'])
        else:
            seeds.extend(d['seeds'])
        h.append(d['H'].T)
    assert len(seeds)==len(set(seeds))==(2100 if blind else 25200)
    if blind: assert not set(seeds).intersection(get('seeds'))
    if REPLICA: assert not set(seeds).intersection(np.load(CACHE/'blind_seeds.npy'))
    save(pref+'seeds',np.array(seeds))
    h=np.stack(h)
    if not blind: h=np.vstack([h[:,tr].reshape(N,928),h[:,va].reshape(NV,928)])
    else: h=h.reshape(2100,928)
    assert np.isfinite(h).all()
    db=20*np.log10(np.maximum(abs(h),1e-12))
    raw=real(h);del h
    inputs=blocks(raw,db)
    for k,z in [('db',db),('complex',raw)]:
        inputs[k]=(z-get('mu_'+k))@get('pca_'+k).T if blind else fit_pca(z,8,k)
    for k,z in inputs.items():
        save(pref+k,normalize(z,k,not blind))
    if not blind:
        Y=real(y); mean=Y.mean(0)
        u=Y-mean
        e,b=np.linalg.eigh(u.T@u)
        basis=b[:,-128:][:,::-1].T
        np.testing.assert_allclose(basis@basis.T,np.eye(128),atol=1e-10)
        scores=u@basis.T
        sd=scores.std(0)
        for k,v in dict(mean=mean,basis=basis,sd=sd,target=np.tile(scores/sd,(7,1)).astype('f')).items():save(k,v)
        print("Output 128 variance",e[-128:].sum()/e.sum(),flush=True)
def vmd(blind=False):
    a=[]; counts=[]; failures=[]
    for s in SNR:
        d=loadmat(OUT/(('blind_' if blind else 'vmd_')+f'{s:02d}.mat'),squeeze_me=True)
        for j in np.where(d['diagV'][:,0]!=1)[0]:
            failures.append(dict(split='blind' if blind else str(tags[j]),row=int(j+1),snr=int(s),diag=d['diagV'][j].tolist()))
        assert d['snr']==s and np.isfinite(d['v']).all() and np.isfinite(d['diagV']).all()
        a.append(d['v'])
        counts.append(int(sum(d['diagV'][:,0]!=1)))
    print('VMD nonconvergence',counts,flush=True)
    if not REPLICA: assert sum(counts)==(3 if blind else 4),counts
    (OUT/('failures_blind.json' if blind else 'failures_dev.json')).write_text(json.dumps(failures,indent=2))
    z=np.stack(a)
    z=z.reshape(2100,8) if blind else np.vstack([z[:,tr].reshape(N,8),z[:,va].reshape(NV,8)])
    for k,w in [('B',z[:,:4]),('C',z[:,4:]),('F',z)]:
        save(('blind_' if blind else '')+k,normalize(w,k,not blind))
def design(k,blind=False):
    take=lambda name:get(('blind_' if blind else '')+name)
    if k in ('A','db','complex','F','S'):return take(k)
    if k in ('full','short'):
        u=np.c_[take('S'),take('db')]/np.sqrt(2)
        if k=='short':return u
    else: u=take(dict(D='F',E='S',H_db='db',H_complex='complex').get(k,k))
    return np.c_[take('A'),u]/np.sqrt(2)
def decode(p):
    return comp((p*get('sd'))@get('basis')+get('mean'))
def project(p):
    b=get("basis");mu=get("mean")
    return comp(((real(p)-mu)@b.T)@b+mu)
if __name__=='__main__':
    CACHE.mkdir(exist_ok=True)
    PRED.mkdir(exist_ok=True)
    for arg in sys.argv[1:]:
        (vmd if 'vmd' in arg else prepare)('blind' in arg)

