"""Validate, lock the chosen pipelines, then score already committed predictions."""
from common import *
from hashlib import sha256
def digest(path):
    h=sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()
def write(name,items):
    with (OUT/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=items[0])
        w.writeheader()
        w.writerows(items)
def dump(name,item):
    (OUT/name).write_text(json.dumps(item,indent=2,sort_keys=True,ensure_ascii=False),encoding='utf8')
def inputs(blind):
    prefix='blindpred_' if blind else 'val_'
    for m in ['LS','RF','XGB','LGB']:
        for k in (CORE+EXTRA if m=='LS' else CORE):
            p=(PRED if blind else MAIN)/(prefix+m+'_'+k+'.npy')
            z=np.load(p,mmap_mode='r')
            assert z.shape==((2100 if blind else NV),(928 if m=='LS' else 128))
            assert np.isfinite(z).all()
            yield m,k,p
def evaluate(truth,blind):
    allm={};details=[];snrs=[]
    groups=len(truth)//14
    def record(method,z):
        # Total RMSE and equal-weight family losses; no frequency pseudo-replicates.
        loss=(abs(z-truth)**2).reshape(7,groups,2,928).mean((2,3))
        assert np.isfinite(loss).all()
        allm[method]=loss
        r=np.sqrt(loss.mean())
        family=np.sqrt(loss.mean(0))
        details.append(dict(method=method,rmse=r,relative_pct=100*r/np.sqrt(np.mean(abs(truth)**2)),
                       median=np.median(family),p95=np.quantile(family,.95),maximum=family.max()))
        snrs.append(dict(method=method,**{str(s):v for s,v in zip(SNR,np.sqrt(loss.mean(1)))}))
    record('MEAN',y.mean(0))
    record('FLOOR128',project(truth))
    for m,k,p in inputs(blind):
        z=np.load(p)
        if m=='LS':
            record('LS_'+k,z)
            if k not in CORE:continue
            estimate=project(z)
            method='LS128_'+k
        else:
            estimate=decode(z)
            method=m+'_'+k
        record(method,estimate)
        # Orthogonality identity for every SNR and family.
        retained=(abs(estimate-project(truth))**2).reshape(7,groups,2,928).mean((2,3))
        np.testing.assert_allclose(allm[method],retained+allm["FLOOR128"],atol=1e-8,rtol=1e-7)
    assert len(allm)==33
    prefix='blind' if blind else 'validation'
    write(prefix,details);write(prefix+'_snr',snrs)
    np.savez(OUT/(prefix+'_loss.npz'),**allm)
    return allm
def lock():
    assert not REPLICA
    assert not (OUT/'lock.json').exists()
    files={p.name:digest(p) for _,_,p in inputs(False)}
    allm=evaluate(vtruth,False)
    choose=lambda keys:min(keys,key=lambda k:(allm[k].mean(),k))
    selected=dict(common=choose([m+'_'+k for m in MODELS for k in CORE]),
        full=choose(['LS_'+k for k in CORE+EXTRA]))
    for m in MODELS: selected[m]=choose([m+'_'+k for k in CORE])
    selected['common_no_vmd']=choose([m+'_'+k for m in MODELS for k in CORE if k!='D'])
    selected['full_no_vmd']=choose(['LS_'+k for k in CORE+EXTRA if k not in ('B','C','D','F')])
    for k in CORE+EXTRA:
        if k in CORE:
            for m in ['RF','XGB','LGB']:
                assert len(list((CACHE/(m+'_'+k)).glob('*.model' if m!='RF' else '*.pkl')))==(10 if m=='RF' else 128)
        assert (CACHE/('LS_'+k)/'alpha.npy').exists()
    files['plan']=digest(ROOT/'docs/experiment_log/fair3600_plan.md')
    for p in Path(__file__).parent.glob('*.py'):
        files[p.name]=digest(p)
    dump('lock.json',dict(selected=selected,hashes=files))
    print('Locked',selected,flush=True)
def seal():
    lockdata=json.loads((MAIN/'lock.json').read_text(encoding='utf8'))
    assert not (OUT/'blind_loss.npz').exists()
    for _,_,p in inputs(False):assert lockdata['hashes'][p.name]==digest(p)
    assert digest(ROOT/'docs/experiment_log/fair3600_plan.md')==lockdata['hashes']['plan']
    hashes={p.name:digest(p) for _,_,p in inputs(True)}
    assert len(hashes)==len(EXTRA)+4*len(CORE)
    dump('sealed.json',dict(predictions=hashes,lock=digest(MAIN/'lock.json')))
def score():
    assert not (OUT/'blind_loss.npz').exists()
    for folder in (MAIN,MAIN/'replica'):
        assert json.loads((folder/'sealed.json').read_text())['lock']==digest(MAIN/'lock.json')
    sealed=json.loads((OUT/'sealed.json').read_text())
    assert sealed['predictions']=={p.name:digest(p) for _,_,p in inputs(True)}
    test=loadmat(OUT/'blind_labels.mat',squeeze_me=True)
    np.testing.assert_array_equal(test['freq_hz'],lab['freq_hz'])
    assert len(set(test['len']))==150
    r=np.random.RandomState(1426121907 if REPLICA else 20261219)
    np.testing.assert_array_equal(test['len'],np.repeat(500+500*r.rand(150),2))
    np.testing.assert_array_equal(test['loadR'],25+75*r.rand(300))
    if REPLICA:
        pilot=loadmat(ROOT/'datasets/processed/length_pilot.mat',variable_names=['length_m','load_ohm'])
        r0=np.random.RandomState(20261219)
        assert not np.intersect1d(test['len'],np.r_[500+500*r0.rand(150),pilot['length_m'].ravel()]).size
        assert not np.intersect1d(test['loadR'],np.r_[25+75*r0.rand(300),pilot['load_ohm'].ravel()]).size
    assert not set(test['len']).intersection(float(r['length_m']) for r in rows)
    np.testing.assert_array_equal(test['len'][::2],test['len'][1::2])
    assert np.all((test['len']>=500)&(test['len']<=1000))
    assert np.all((test['loadR']>=25)&(test['loadR']<=100))
    assert test['Z'].shape==(928,300) and np.isfinite(test['Z']).all()
    loss=evaluate(np.tile(test['Z'].T,(7,1)),True)
    print('Blind scoring complete',len(loss))
def infer():
    with np.load(OUT/'blind_loss.npz') as z:loss={k:v.mean(0) for k,v in z.items()}
    counts=np.random.default_rng(3314).multinomial(150,np.ones(150)/150,10000)
    boot={k:np.sqrt(counts@v/150) for k,v in loss.items()}
    scores={k:np.sqrt(v.mean()) for k,v in loss.items()}
    ref='LS128_E'
    primary=['RF_E','XGB_E','LGB_E','LS128_A','LS128_D','LS128_H_db']
    def contrast(a,b,alpha):
        delta=boot[a]-boot[b]
        low,high=np.quantile(delta,[alpha/2,1-alpha/2])
        return dict(method=a,reference=b,difference=scores[a]-scores[b],lower=low,upper=high,
            reference_wins=int(sum(loss[a]>loss[b])))
    write("primary",[contrast(k,ref,.05/6) for k in primary])
    write("secondary",[contrast('LS_'+k,'LS_E',.05) for k in CORE+EXTRA if k!='E'])
    write("exploratory_tree_pairs",[contrast('LGB_'+k,'XGB_'+k,.05) for k in CORE])
    write("uncertainty",[dict(method=k,lower=np.quantile(v,.025),upper=np.quantile(v,.975)) for k,v in boot.items()])
    for k in sorted(scores,key=scores.get):print(k,round(scores[k],6))
if __name__=="__main__":
    for step in sys.argv[1:]:
        {'lock':lock,'seal':seal,'score':score,'infer':infer}[step]()

