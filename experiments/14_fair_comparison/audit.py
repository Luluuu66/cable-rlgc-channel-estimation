"""Independent data and coefficient audit. Never used for model selection."""
from common import *
def audit():
    Y=real(y)
    v=real(vtruth)
    assert not (set(fam[tr])&set(fam[va]) or set(fam[te])&set(fam[va]) or set(fam[te])&set(fam[tr]))
    np.testing.assert_allclose(get('mean'),Y.mean(0),atol=1e-9)
    b=get("basis")
    np.testing.assert_allclose(b@b.T,np.eye(128),atol=1e-10)
    z=(Y-Y.mean(0))@b.T
    np.testing.assert_allclose(get("sd"),z.std(0),atol=1e-10)
    for i in range(7):
        np.testing.assert_allclose(get('target')[i*len(tr):(i+1)*len(tr)],z/z.std(0),rtol=1e-6,atol=1e-7)
    for name in ['db','complex']:
        axes=get("pca_"+name)
        np.testing.assert_allclose(axes@axes.T,np.eye(8),atol=1e-10)
    for k in ('A','F','S','G','P','B','C','complex','db'):
        x=get(k)[:N]
        np.testing.assert_allclose(x.mean(0),0,atol=1e-8)
        np.testing.assert_allclose(np.linalg.norm(x,axis=1).dot(np.linalg.norm(x,axis=1))/N,1,atol=1e-8)
        assert np.isfinite(get('blind_'+k)).all()
    for s in SNR:
        # Check that the original channel actually generated the row at that position.
        h=loadmat(SRC/f'data_{s:02d}.mat',variable_names=['H'])['H'].T
        k=s//5
        mu,sd=get('scale_A')
        for ids,i in [(tr,k*len(tr)),(va,N+k*len(va))]:
            np.testing.assert_allclose(get('A')[i:i+len(ids)]*np.sqrt(1856)*sd+mu,real(h[ids]),atol=1e-12)
    alpha=np.load(CACHE/'LS_E/alpha.npy',mmap_mode='r')
    bias=np.load(CACHE/'LS_E/bias.npy')
    x=design('E')
    from scipy.spatial.distance import cdist
    idx=np.array([0,97,215,302,448,522,629])
    q=np.exp(-cdist(x[N+idx],x[:N],metric="sqeuclidean")/8)
    pred=comp(q@alpha+bias)
    np.testing.assert_allclose(pred,np.load(OUT/'val_LS_E.npy')[idx],atol=2e-6,rtol=1e-7)
    yproj=project(vtruth)
    predproj=project(np.load(OUT/'val_LS_E.npy'))
    np.testing.assert_allclose(rmse(predproj)**2,rmse(yproj)**2+rmse(predproj,yproj)**2,atol=1e-8)
    import importlib.metadata as md
    info={m:md.version(m) for m in ['numpy','scipy','scikit-learn','xgboost','lightgbm']}
    info.update(train_families=len(tr)//2,validation_families=len(va)//2,unused_legacy_test=len(te)//2,
        used_train_rows=N,grid=lab['freq_hz'].shape[0],basis_variance=float((z*z).sum()/np.sum((Y-Y.mean(0))**2)),
        baseline=rmse(np.load(OUT/'val_LS_E.npy')),floor=rmse(yproj),checked_E_queries=idx.tolist())
    (OUT/'audit.json').write_text(json.dumps(info,indent=2))
    print(info,flush=True)
if __name__=='__main__':audit()

