"""Frozen-parameter native trees. No blind labels. Resume only completed chunks."""
from common import *
from concurrent.futures import ThreadPoolExecutor
import pickle,gc
from threadpoolctl import threadpool_limits
def run(model,k,blind=False):
    import xgboost as xgb
    import lightgbm as lgb
    from sklearn.ensemble import RandomForestRegressor
    start=time.monotonic()
    if REPLICA: assert blind
    predfile=(PRED if blind else OUT)/(('blindpred_' if blind else 'val_')+model+'_'+k+'.npy')
    if predfile.exists():return
    print('start',model,k,blind,flush=True)
    x=np.ascontiguousarray(design(k,blind),dtype='f')
    query=x if blind else x[N:]
    train=x[:N]
    target=get('target')
    folder=CACHE/(model+'_'+k)
    folder.mkdir(exist_ok=True)
    def chunk(cols):
        if not blind and model=='XGB':
            dm=xgb.QuantileDMatrix(train,max_bin=31,nthread=1)
        if not blind and model=='LGB':
            cfg=dict(objective='regression',learning_rate=.1,feature_fraction=.1,num_leaves=16,
                max_depth=3,max_bin=31,min_data_in_leaf=8,num_threads=1,force_col_wise=True,
                verbosity=-1,seed=42,deterministic=True,feature_pre_filter=False)
            dm=lgb.Dataset(train,params=cfg,free_raw_data=False).construct()
        results=[]
        for j in cols:
            path=folder/f'{j}.model'
            if model=='XGB':
                if path.exists():
                    tree=xgb.Booster(params={'nthread':1})
                    tree.load_model(bytearray(path.read_bytes()))
                    tree.set_param({'nthread':1})
                else:
                    assert not blind
                    dm.set_label(np.ascontiguousarray(target[:,j]))
                    tree=xgb.train(dict(objective='reg:squarederror',tree_method='hist',max_bin=31,max_depth=3,
                        eta=.1,colsample_bytree=.1,nthread=1,base_score=0.,seed=42),dm,num_boost_round=320)
                    tmp=path.with_suffix('.tmp')
                    tmp.write_bytes(tree.save_raw()); tmp.replace(path)
                result=tree.inplace_predict(query)
            else:
                if path.exists():
                    tree=lgb.Booster(model_str=path.read_text(encoding="utf8"))
                else:
                    assert not blind
                    dm.set_label(np.ascontiguousarray(target[:,j]))
                    tree=lgb.train(cfg,dm,num_boost_round=320)
                    tmp=path.with_suffix('.tmp')
                    tmp.write_text(tree.model_to_string(),encoding='utf8');tmp.replace(path)
                result=tree.predict(query,num_threads=1)
            results.append(result)
            if not blind and (j%16==0 or j%16==15):
                print(model,k,j,round(time.monotonic()-start,1),flush=True)
        return np.stack(results,axis=1)
    if model=='RF':
        preds=[]
        for j in range(10):
            path=folder/f'{j}.pkl'
            if path.exists():
                with path.open('rb') as fp:rf=pickle.load(fp)
            else:
                assert not blind
                rf=RandomForestRegressor(n_estimators=10,max_depth=14,min_samples_leaf=5,max_features='sqrt',n_jobs=3,random_state=42)
                # Same tree RNG sequence as a single 100-tree forest.
                rng=np.random.RandomState(42)
                rng.randint(np.iinfo(np.int32).max,size=10*j)
                rf.set_params(random_state=rng)
                rf.fit(train,target)
                tmp=path.with_suffix('.tmp')
                with tmp.open('wb') as fp:pickle.dump(rf,fp,protocol=5)
                tmp.replace(path)
            preds.append(rf.predict(query))
            del rf
        p=np.mean(preds,axis=0)
    else:
        with threadpool_limits(limits=1,user_api="openmp"), ThreadPoolExecutor(max_workers=2) as pool:
            p=np.column_stack(list(pool.map(chunk,np.array_split(np.arange(128),2))))
    assert p.shape==(len(query),128) and np.isfinite(p).all()
    np.save(predfile,p)
    print("done",model,k,round(time.monotonic()-start,1),flush=True)
if __name__=="__main__":
    for k in sys.argv[2:]:
        for m in ('RF','XGB','LGB'):
            run(m,k,sys.argv[1]=='blind')
            gc.collect()

