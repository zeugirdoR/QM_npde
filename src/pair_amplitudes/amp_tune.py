"""Freeze all tuning choices on development samples only."""
import sys,json
from pathlib import Path
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pairamp as pa,study,trials,turns
T=(0.,.25,1.,4.,-1.)
A=(0.,.25,-.25,.6,-.6,1.5,-1.5,3.,-3.)
L=(0.,.75,-.75,2.,-2.)
ABC=list(product(A,A,L));GRID=[(t,*z) for t in T for z in ABC]
CG=list(product(np.linspace(0,1,11),np.linspace(0,1,11),[-1.,-.5,0.,.5,1.,1.5,2.]))
def data(r,n=None):
    name=r['case'];_,d,b=next(x for x in trials.CASES if x[0]==name)
    g=pa.Grid(d,b);X,W=trials.sample(name,g,r['n'],r['seed'])
    src=turns.source(g,X)
    return g,src,pa.encode(g,src,n),W
def gains(f,params):
    u,v,a=np.atleast_2d(params).T[:,:,None]
    return np.clip(np.where(np.arange(len(f.h))<f.n,u,v)+a*(f.h-.5),0.,1.)
def classical(f,params,squared=False):
    m=gains(f,params)[0]
    if not squared:return f.diag(m)
    u=(f.R[0]+m@f.R[1:])**2
    return u/u.sum()
def scores(r):
    g,src,f,W=data(r);w=W.mean(0)
    def loss(q):return np.sqrt(np.maximum(0.,1.-np.sqrt(q)@w))
    def calc(p):
        return np.concatenate([loss(f.batch(p[k:k+96])) for k in range(0,len(p),96)])
    ret={key:[] for key in ('net','deph','prod','ind','diag')}
    for t in T:
        args=f.setting(t,ABC);p=pa.full(*args)
        ret['net'].extend(calc(p))
        m=pa.moments(p)[:,pa.xor(f.n)[0,1:]]
        ret['ind'].extend(calc(pa.law_signs(m[:,:f.n])))
        for j in range(0,len(m),128):ret['diag'].extend(loss(f.diag(m[j:j+128])))
        for k in ['deph','prod']:ret[k].extend(calc(pa.law_signs(pa.local(*args,k))))
    m=gains(f,CG);ret['class']=[];ret['square']=[]
    for j in range(0,len(m),128):
        u=m[j:j+128];q=(f.R[0]+u@f.R[1:])**2
        ret['square'].extend(loss(q/q.sum(1,keepdims=True)))
        ret['class'].extend(loss(f.diag(u)))
    return ret
def select(db,idx):
    cfg={}
    for key in ('net','deph','prod','ind','diag','class','square','noedge','exchange','shared','vacuum'):
        grid=CG if key in ('class','square') else GRID
        s=db[key if key in db else 'net'][idx].mean(0)
        if key not in db:
            use={'noedge':[a==b==l==0 for t,a,b,l in grid],'shared':[l==0 for t,a,b,l in grid],
                 'exchange':[a==l==0 for t,a,b,l in grid],'vacuum':[t<0 for t,a,b,l in grid]}[key]
            s=np.where(use,s,np.inf)
        j=np.flatnonzero(s<=s.min()+1.e-13)[0];cfg[key]=grid[j]
        print(key,cfg[key],s[j])
    return cfg
if __name__=='__main__':
    dev=study.read('development.json')[::6];assert len(dev)==96
    if '--read' in sys.argv:db=np.load('amp_dev.npz')
    else:
        with ProcessPoolExecutor(7) as pool:parts=list(pool.map(scores,dev))
        db={k:np.array([r[k] for r in parts]) for k in parts[0]}
    cfg={}
    for n in (0,4096,65536):
        print('n',n);cfg[str(n)]=select(db,[i for i,r in enumerate(dev) if n==0 or r['n']==n])
    if '--save' in sys.argv:
        np.savez_compressed('amp_dev.npz',**db)
        Path('amp_policy.json').write_text(json.dumps(cfg,indent=2))
    else:
        ref=np.load('amp_dev.npz')
        for k in db:np.testing.assert_allclose(db[k],ref[k],atol=1.e-9,rtol=0.)
        assert all(list(z)==study.read('amp_policy.json')['0'][k] for k,z in cfg['0'].items())
