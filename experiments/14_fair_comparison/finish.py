"""Continue after the active MATLAB/LS/tree jobs. Never bypass a missing set of predictions."""
import os,sys,subprocess,time,json,hashlib
from pathlib import Path
base=Path(__file__).resolve().parent
root=base.parents[1]
out=root/'results/14_fair_comparison'
cache=Path('D:/cable_fair_3600_local')
def task(name,*args):
    print(time.ctime(),name,*args,flush=True)
    start=time.time()
    subprocess.run([sys.executable,"-B",str(base/name),*args],check=True,cwd=root)
    print(time.ctime(),"elapsed",round(time.time()-start,1),flush=True)
def ready(p):
    return p.exists() and p.stat().st_size>0 and time.time()-p.stat().st_mtime>3
def run():
    if not ready(out/'blind_labels.mat'):
        return False
    if not ready(cache/'blind_F.npy'):
        task('common.py','vmd','blind','blind_vmd')
    if not (out/'lock.json').exists():
        report=root/'docs/experiment_log/fair3600.md'
        if not report.exists() or any(ready(p) and p.stat().st_mtime>report.stat().st_mtime
                                      for p in out.glob('val_*.npy')):
            task('report.py')
    # Close both development branches before any blind prediction.
    if ready(out/'val_LS_full.npy') and not ready(out/'val_LS_F.npy'):
        task('kernel.py','dev','D','B','C','F')
    if ready(out/'val_LGB_H_db.npy') and not ready(out/'val_LGB_D.npy'):
        task('trees.py','dev','D')
    expected=['LS_'+k for k in ('A','D','E','H_db','B','C','F','db','complex','H_complex','short','full','S','G','P')]
    expected.extend(m+'_'+k for m in ('XGB','LGB','RF') for k in ('A','D','E','H_db'))
    if not all(ready(out/f'val_{k}.npy') for k in expected):
        return False
    if not (out/'lock.json').exists():task('score.py','lock')
    if not ready(out/'replica/blind_labels.mat'): return False
    if not ready(cache/'replica/blind_F.npy'): task('common.py','blind','blind_vmd','--replica')
    runs=[(out,[]),(out/'replica',['--replica'])]
    for folder,flags in runs:
        if not (folder/'sealed.json').exists():
            task('kernel.py','blind','A','D','E','H_db','B','C','F','db','complex','H_complex','short','full','S','G','P',*flags)
            task('trees.py','blind','A','D','E','H_db',*flags)
            task('score.py','seal',*flags)
    for folder,flags in runs:
        if not (folder/'blind_loss.npz').exists():task('score.py','score',*flags)
        task('score.py','infer',*flags)
    task('verify.py')
    task('verify.py','--replica')
    task('report.py')
    return True
if __name__=='__main__':
    while not run():
        time.sleep(20)

