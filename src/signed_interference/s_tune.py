"""Single development calibration for both sample sizes. Refit by size as a sensitivity check."""
import sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from functools import lru_cache
import numpy as np
import signed as s, study, s_tangent
X=(0.,.35,.6,.8,.93,.99,1.)
P=list(product((0,1,2),(.01,.5,8.,128.),(.0625,.125,.25,.5,1.,2.)))+[(1,.5,0.)]
GRID=[(x,*p) for x in X for p in P]
@lru_cache(None)
def first(n):
    i,j,m,p=s.pa.compact(n)
    r=np.unique(p,return_index=True)[1]
    return i[r],j[r]
def calc(unit,x):
    f=unit.f;n=f.n;q,D,J,G=unit.geom(x);a=s.rotation(n,J,G,unit.m,P)
    net=f.batch(s.dense(n,a,x))
    deph=f.batch(s.dense(n,a,x,True))
    cl=s.classical(q,D,a)
    M=s_tangent.gram(n,a,x)
    i,j=first(n);tan=s.law(f.offset+M[:,i,j]@f.map)
    return dict(net=net,deph=deph,root=cl,tangent=tan)
def scores(r):
    g,Xb,W,folds=s.data(r);w=W.mean(0)
    ret={k:[] for k in ['net','deph','root','tangent']}
    for x in X:
        A,B=(calc(f,x) for f in folds)
        for k in ret:ret[k].extend(np.sqrt(np.maximum(0.,1.-np.sqrt((A[k]+B[k])*.5)@w)))
    return ret
def select(db,idx):
    cfg={}
    for key in ('net','deph','root','tangent','empirical','smoothed','local','zero','vacuum','pilot'):
        score=db[key if key in db else 'net'][idx].mean(0)
        if key not in db:
            if key in ('empirical','smoothed','local'):mask=[k==('empirical','smoothed','local').index(key) for x,k,r,t in GRID]
            if key=='zero':mask=[t==0. for x,k,r,t in GRID]
            if key=='vacuum':mask=[x==0. for x,k,r,t in GRID]
            if key=='pilot':mask=[x==1. for x,k,r,t in GRID]
            score=np.where(mask,score,np.inf)
        j=np.flatnonzero(score<=score.min()+1.e-13)[0]
        cfg[key]=GRID[j];print(key,cfg[key],score[j])
    return cfg
if __name__=='__main__':
    dev=study.read('development.json')[::6];assert len(dev)==96
    if '--read' in sys.argv:db=np.load('s_dev.npz')
    else:
        with ProcessPoolExecutor(6) as pool:parts=list(pool.map(scores,dev))
        db={k:np.array([r[k] for r in parts]) for k in parts[0]}
    cfg={}
    for n in (0,4096,65536):
        print('n',n);cfg[str(n)]=select(db,[i for i,r in enumerate(dev) if n==0 or r['n']==n])
    if '--save' in sys.argv:
        np.savez_compressed('s_dev.npz',**db);Path('s_policy.json').write_text(json.dumps(cfg,indent=2))
    else:
        ref=np.load('s_dev.npz')
        for k in db:np.testing.assert_allclose(db[k],ref[k],atol=1.e-9,rtol=0.)
        assert all(list(z)==study.read('s_policy.json')['0'][k] for k,z in cfg['0'].items())
