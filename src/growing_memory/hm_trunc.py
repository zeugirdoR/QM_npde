"""Middle-cut approximation of the emitted history. P a is retained exactly."""
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,sys,numpy as np
import hm_test as ev,memory as hm,signed as sg,study
from experiment import average
@lru_cache(16)
def trunc(m,angles,chi):
    beta,delta,gamma,eta=angles
    x=hm.emitted(m,beta,delta);a,b,c=np.linalg.svd(x.reshape(1<<(m//2),-1),full_matrices=False)
    y=((a[:,:chi]*b[:chi])@c[:chi]).ravel()
    y/=np.linalg.norm(y)
    C=object.__new__(hm.Compiled);C.m=m;D=len(y)
    C.Z=np.empty((D,D));C.gram=np.zeros((D,m));C.phase=hm.hm_graph.phase(m)
    hm.lib().compile_map(m,gamma,eta,*[v.ctypes.data for v in (y,C.Z,C.gram)])
    return C,float(b[chi:]@b[chi:])
def job(row):
    g,X,W,folds=sg.data(row);truth=W.mean(0);p=ev.policy()['net']
    data=hm.batch([hm.history(v,p) for v in folds])
    angles=tuple(p[1:]);mass=np.sum(data.w**2)/2
    q=hm.compiled(data.m,*angles).laws(data)['net'].mean(0)
    res={'net':float(np.sqrt(max(0.,1.-np.sqrt(q)@truth)))}
    assert abs(res['net']-row['res']['net'])<2.e-9
    out={}
    for chi in [2,4,8]:
        C,eps=trunc(data.m,angles,chi)
        z=C.laws(data)['net'].mean(0)
        h=np.linalg.norm(np.sqrt(z)-np.sqrt(q))/np.sqrt(2.)
        bound=np.sqrt(mass*eps/(1+np.sqrt(max(0.,1.-eps))))
        assert h<bound+1e-10
        name='rank'+str(chi)
        res[name]=float(np.sqrt(max(0.,1.-np.sqrt(z)@truth)))
        out[name]=[float(h),float(bound),float(.5*np.abs(q-z).sum())]
    return dict(seed=row['seed'],case=row['case'],n=row['n'],res=res,details=out)
def report(rows):
    for stress in [False,True]:
        w=[r for r in rows if r['case'].startswith('sign')==stress]
        print('STRESS' if stress else 'ORDINARY',len(w),'net',average(w,'net'))
        for k in w[0]['details']:
            x=np.array([r['details'][k] for r in w])
            print(k,average(w,k),'approx minus net',study.interval(w,k,'net'),'H-to-net, bound, TV means',x.mean(0),'maxima',x.max(0))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('hm_trunc.json'));sys.exit()
    with ProcessPoolExecutor(5) as pool:rows=list(pool.map(job,study.read('hm_results.json'),chunksize=5))
    report(rows)
    if '--save' in sys.argv:Path('hm_trunc.json').write_text(json.dumps(rows,separators=(',',':')))
    else:
        for r,v in zip(rows,study.read('hm_trunc.json'),strict=True):
            assert r['seed']==v['seed'] and max(abs(a-v['res'][k]) for k,a in r['res'].items())<2.e-9
