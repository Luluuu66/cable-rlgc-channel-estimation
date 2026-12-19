"""Paired mechanism study. Run from repository root with cable-ml Python."""
import sys, csv, hashlib
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.spatial.distance import cdist
from scipy.linalg import eigh, solve

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root), str(root/'experiments/13_length_pilot')]
from run import validate, TRAIN, VALID, INNER, OUTER
from src.training.regression import normalize, WIDTHS, LAMBDAS, predict
from src.features.statistical import band_stats

out = root/'results/15_band_mechanism'
held = np.r_[INNER, OUTER]


def save(name, rows):
    with (out/(name+'.csv')).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def blocks(h, v):
    db = 20*np.log10(np.maximum(abs(h), 1e-12))
    rms = 10*np.log10(np.mean(abs(h)**2, axis=1, keepdims=True))
    e = band_stats(db)
    order = e[:, :4].argsort(axis=1)
    t = np.take_along_axis(e, np.c_[order, order+4], axis=1)
    print('Original order fraction', np.unique(order, axis=0, return_counts=True)[1].max()/len(h))
    yield 'A', np.c_[h.real,h.imag]
    yield 'E', e
    yield 'G', np.c_[db.mean(1), db.std(1)]
    yield 'R', rms
    yield 'N', band_stats(db-rms)
    yield 'C', band_stats(db-db.mean(1,keepdims=True))
    yield 'T', t
    yield 'M', db.mean(1,keepdims=True)
    yield 'V', db.std(1,keepdims=True)
    yield 'B', e[:,:4]
    yield 'Q', e[:,4:]
    for seed in range(42,62):
        idx = np.random.default_rng(seed).random((len(e),4)).argsort(axis=1)
        yield f'U{seed}', np.take_along_axis(e,np.c_[idx,idx+4],axis=1)
    yield 'D', v
    yield 'X', np.random.default_rng(3314).normal(size=e.shape)
    for seed in range(42,62):
        yield f'P{seed}', band_stats(db[:,np.random.default_rng(seed).permutation(928)])


def distances(h,v):
    for name, x in blocks(h,v):
        z = normalize(x, TRAIN)
        d = cdist(z,z[TRAIN],'sqeuclidean')
        if name=='A':
            a = d
            raw = z
            np.testing.assert_allclose(cdist(np.c_[z,z]/np.sqrt(2),np.c_[z[TRAIN],z[TRAIN]]/np.sqrt(2),'sqeuclidean'),a,atol=1e-11)
            yield 'A',a
        else:
            if name=='E':
                both = np.c_[raw,z]/np.sqrt(2)
                np.testing.assert_allclose(cdist(both,both[TRAIN],'sqeuclidean'),(a+d)/2,atol=1e-11)
            for p in (25,50,75,100):
                yield name+f'_{p}', (1-p/100)*a+p/100*d


def center(k):
    col = k[TRAIN].mean(0)
    return k-col-k.mean(1,keepdims=True)+col.mean()


def select(h,y,v,lam):
    # Validation SSE from rotated target Gram matrix; no held labels.
    mu = y[TRAIN].mean(0)
    yt, yv = y[TRAIN]-mu, y[VALID]-mu
    gram = (yt@yt.conj().T).real
    cross = (yv@yt.conj().T).real
    yy = np.vdot(yv,yv).real
    grid, chosen = [], {}
    for key,d in distances(h,v):
        for w in WIDTHS:
            k = center(np.exp(-d[:510]/(2*w*w)))
            eig,u = eigh(k[TRAIN])
            q = k[VALID]@u
            b = (q.T@q)*(u.T@gram@u)
            c = (q*(cross@u)).sum(0)
            r = 1/(eig[:,None]+lam)
            mse = (yy-2*c@r+((b@r)*r).sum(0))/yv.size
            assert np.all(np.isfinite(mse) & (mse>0))
            for l,err in zip(lam,np.sqrt(mse)):
                row = dict(model=key,width=w,lam=l,val=err,cond=(eig[-1]+l)/(eig[0]+l))
                grid.append(row)
                if key not in chosen or err<chosen[key]['val']:
                    chosen[key]=row
        if key=='E_50': print('E selected',chosen[key],flush=True)
        if len(lam)==len(LAMBDAS) and key=='E_50':
            break
    return chosen,grid


def fit(d,y,row):
    k = np.exp(-d/(2*row['width']**2))
    kc = center(k)
    m = kc[TRAIN]+row['lam']*np.eye(len(TRAIN))
    rhs = kc[420:].T
    sol = solve(m,rhs,assume_a='pos')
    residual = np.linalg.norm(m@sol-rhs)/np.linalg.norm(rhs)
    assert residual<1e-6
    mu = y[TRAIN].mean(0)
    pred = mu+sol.T@(y[TRAIN]-mu)
    val = np.sqrt(np.mean(abs(pred[:90]-y[VALID])**2))
    if 'val' in row:
        np.testing.assert_allclose(val,row['val'],atol=1e-6,rtol=0)
    return pred[90:],residual


def main():
    old = loadmat(root/'datasets/processed/length_pilot.mat',squeeze_me=True)
    h,y = validate(old)
    base,_ = select(h,y,old['features'],LAMBDAS)
    for key,d in distances(h,old['features']):
        if key in ('A','E_50'):
            row = base[key]
            k = np.exp(-d/(2*row['width']**2))
            p = predict(k[TRAIN],k[held],y[TRAIN],row['lam'])
            score = np.sqrt((abs(p-y[held])**2).reshape(2,-1).mean(1))
            print('Pilot',key,score,flush=True)
            np.testing.assert_allclose(score, [2.92582556,4.22564469] if key=='A' else [1.59044454,4.30137268],atol=1e-6,rtol=0)
        if key=='E_50': break
    data = loadmat(out/'data.mat',squeeze_me=True)
    h,y = validate(data)
    for field in ('length_m','noise_seed'):
        assert not np.intersect1d(old[field],data[field]).size
    chosen,grid = select(h,y[:510],data['features'],np.r_[1e-8,1e-7,LAMBDAS])
    save('grid',grid)
    save('locked',list(chosen.values()))
    print('Locked',len(grid),hashlib.sha256((out/'data.mat').read_bytes()).hexdigest(),flush=True)
    losses, diagnostics = {}, []
    def record(key,p):
        losses[key] = (abs(p-y[held])**2).reshape(2,45,2,928).mean((2,3))
    record('mean',y[TRAIN].mean(0))
    for key,d in distances(h,data['features']):
        p,res = fit(d,y,chosen[key])
        record(key,p)
        diagnostics.append(dict(**chosen[key],residual=res))
        fixed = chosen['E_50']
        record('fixed_'+key,fit(d,y,dict(width=fixed['width'],lam=fixed['lam']))[0])
    save('diagnostics',diagnostics)
    np.savez(out/'loss.npz',**losses)


if __name__=='__main__':
    main()

