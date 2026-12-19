"""Verify committed predictions, group-level scores and frozen choices without opening blind labels."""
from common import *
from score import digest, inputs
def records(key):
    with (OUT/(key+'.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))
def check():
    lock=json.loads((MAIN/'lock.json').read_text(encoding='utf8'))
    sealed=json.loads((OUT/'sealed.json').read_text(encoding='utf8'))
    assert sealed['lock']==digest(MAIN/'lock.json')
    for blind in (False,True):
        outputs=sealed['predictions'] if blind else lock['hashes']
        for _,_,p in inputs(blind):
            assert outputs[p.name]==digest(p)
        if not blind and REPLICA:continue
        key='blind' if blind else 'validation'
        total=150 if blind else 45
        scores={r['method']:float(r['rmse']) for r in records(key)}
        snrs={r['method']:[float(r[str(s)]) for s in SNR] for r in records(key+'_snr')}
        with np.load(OUT/(key+'_loss.npz')) as d:
            assert set(scores)==set(snrs)==set(d.files) and len(scores)==33
            for name,z in d.items():
                assert z.shape==(7,total) and np.isfinite(z).all() and z.min()>=0
                np.testing.assert_allclose(np.linalg.norm(np.sqrt(z))/np.sqrt(z.size),scores[name],rtol=1e-10)
                np.testing.assert_allclose(np.sqrt(z.mean(1)),snrs[name],rtol=1e-10)
                if name.split('_')[0] in MODELS:
                    assert (z>=d["FLOOR128"]-1e-8).all()
            if not blind:
                choices=lock["selected"]
                for variant,keys in [('common',[m+'_'+k for m in MODELS for k in CORE]),('full',['LS_'+k for k in CORE+EXTRA])]:
                    for mode in ('','_no_vmd'):
                        names=[k for k in keys if not mode or k.split('_',1)[1] not in ('B','C','D','F')]
                        assert choices[variant+mode]==min(names,key=lambda k:(scores[k],k))
            else:
                primary=records('primary')
                assert len(primary)==6
                for r in primary:
                    a,b=r["method"],r["reference"]
                    np.testing.assert_allclose(float(r["difference"]),scores[a]-scores[b],atol=1e-10)
                    assert int(r["reference_wins"])==np.count_nonzero(d[a].sum(0)>d[b].sum(0))
                    assert float(r['lower'])<=float(r['upper'])
    print("Verified 27 pairs of prediction files, 33 scores per split, frozen selection and six contrasts.")
if __name__=='__main__':check()

