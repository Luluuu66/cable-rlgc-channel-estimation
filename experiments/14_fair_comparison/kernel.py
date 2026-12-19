"""Exact full-output LS-SVM. Coefficients are independent of query rows."""
from common import *
import tempfile
from scipy.linalg.lapack import dpotrf
cfg=dict(width=2.,lam=1.e-6)
def blocked_solve(x,norms,kernel,Y,scratch):
    """Left-looking tiled Cholesky. Store only lower tiles on disk."""
    from scipy.linalg.blas import dgemm, dtrsm, dsyrk
    width = 2400
    blocks = [slice(i,min(i+width,len(x))) for i in range(0,len(x),width)]
    def tile(i,j,mode='r'):
        shape = tuple(blocks[k].stop-blocks[k].start for k in (i,j))
        return np.memmap(scratch/f"L{i}_{j}.dat",mode=mode,dtype="float64",shape=shape,order="F")
    def update(c,a,b):
        return dgemm(-1,a,b,beta=1,c=c,trans_b=True,overwrite_c=True)
    result = []
    for i,si in enumerate(blocks):
        yblock = np.column_stack([Y[np.arange(si.start,si.stop)%len(Y)],np.ones(si.stop-si.start)]).copy(order="F")
        for j,sj in enumerate(blocks[:i+1]):
            t = kernel(x[sj],x[si],norms[sj],norms[si]).T
            if i==j:
                np.fill_diagonal(t,1+cfg["lam"])
                for k in range(j):
                    t = dsyrk(-1,tile(i,k),beta=1,c=t,lower=True,overwrite_c=True)
                t,info = dpotrf(t,lower=True,overwrite_a=True,clean=0)
                assert info==0
                yblock = dtrsm(1,t,yblock,lower=True,overwrite_b=True)
            else:
                for k in range(j):
                    t = update(t,tile(i,k),tile(j,k))
                t = dtrsm(1,tile(j,j),t,side=1,lower=True,trans_a=True,overwrite_b=True)
                yblock = dgemm(-1,t,result[j],beta=1,c=yblock,overwrite_c=True)
            dest = tile(i,j,"w+")
            dest[:] = t
            del dest,t
        result.append(yblock)
        print("Cholesky rows",si.stop,flush=True)
    for i in reversed(range(len(blocks))):
        for j in range(i+1,len(blocks)):
            result[i] = dgemm(-1,tile(j,i),result[j],trans_a=True,beta=1,c=result[i],overwrite_c=True)
        result[i] = dtrsm(1,tile(i,i),result[i],lower=True,trans_a=True,overwrite_b=True)
    return result



def kernel(left,right,nl,nr):
    z=left@right.T
    z*=-2
    z+=nl[:,None]
    z+=nr
    np.maximum(z,0,out=z)
    z*=-.5/cfg['width']**2
    return np.exp(z,out=z)

def fit(x,norms,folder):
    target=real(y)
    mu=target.mean(0)
    u=target-mu
    with tempfile.TemporaryDirectory(dir=CACHE) as scratch:
        blocks=blocked_solve(x,norms,kernel,u,Path(scratch))
    # Free intercept with the Schur complement of the constant column.
    sums=sum((b.sum(0) for b in blocks))
    correction=sums[:-1]/sums[-1]
    beta=mu+correction
    tmp=folder/'alpha.new.npy'
    alpha=np.lib.format.open_memmap(tmp,'w+',dtype=np.float64,shape=(N,1856))
    first=0
    for b in blocks:
        last=first+len(b)
        alpha[first:last]=b[:,:-1]-b[:,[-1]]*correction
        first=last
    assert first==N
    del blocks,alpha
    np.save(folder/'bias.npy',beta)
    tmp.replace(folder/'alpha.npy')

def predict(q,x,norms,a,b):
    pred=[]
    for i in range(0,len(q),160):
        v=q[i:i+160]
        pred.append(kernel(v,x,np.einsum('ij,ij->i',v,v),norms)@a+b)
    return np.vstack(pred)

def run(k,blind=False):
    start=time.monotonic()
    if REPLICA: assert blind
    path=(PRED if blind else OUT)/(('blindpred_' if blind else 'val_')+'LS_'+k+'.npy')
    if path.exists():return
    X=design(k)
    x=X[:N]
    assert np.isfinite(X).all()
    norms=np.einsum('ij,ij->i',x,x)
    np.testing.assert_allclose(norms.mean(),1,atol=1e-8)
    folder=CACHE/('LS_'+k)
    folder.mkdir(exist_ok=True)
    print('start LS',k,flush=True)
    if not (folder/'alpha.npy').exists():
        assert not blind
        fit(x,norms,folder)
    a=np.load(folder/'alpha.npy',mmap_mode='r')
    b=np.load(folder/'bias.npy')
    if not blind:
        probes=np.linspace(0,N-1,16,dtype=int)
        delta=predict(x[probes],x,norms,a,b)+cfg['lam']*a[probes]-real(y)[probes%len(y)]
        print('residual',abs(delta).max(),flush=True)
        assert abs(delta).max()<1e-4
    pred=comp(predict(design(k,True) if blind else X[N:],x,norms,a,b))
    assert np.isfinite(pred).all()
    if not blind and k=='E':
        ref=np.load(OUT.parent/'12_learning_curve/extended3600/stage_3600.npz')
        loss=(abs(pred-vtruth)**2).reshape(7,45,2,928).mean((2,3))
        np.testing.assert_allclose(loss,ref['mse'],rtol=1e-6,atol=1e-9)
        print("LS-E verified",rmse(pred),flush=True)
    np.save(path,pred)
    print('done LS',k,round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    for k in sys.argv[2:]:
        run(k,sys.argv[1]=='blind')

