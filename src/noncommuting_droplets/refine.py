"""Secondary, phase-adaptive calibration with a common noise threshold of 1."""
import numpy as np,study as sc,truth,turns as t,phase
from roots import Grid
import sys,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
G=(0.,.125,.25,.375,.5,.625,.75,.875,1.,1.125,1.25)
ORD=('PQ','QP')
pairs=[(order,a,b) for order in ORD for a in G for b in G]
fixed=[(order,a,b) for order in ORD for a in G[1:] for b in [*G[1:],*[-u for u in G[1:]]]]
active=[(order,a,b) for order in ORD for a in (.25,.5,.75,1.) for b in (.25,.5,.75,1.)]
blend=(.125,.25,.5,.75,1.)
shr=[(order,a,b) for order in ORD for a in np.arange(0,.601,.05) for b in np.arange(0,.601,.05)]
def grid():
    return dict(fixed=fixed,deph=pairs,adaptive=[v+(w,) for v in active for w in blend],shrink=shr)
def scoring(C,W):
    x,u,v,z,w=C.info()
    H=lambda q:np.sqrt(np.maximum(0,1-np.sqrt(np.maximum(q,0))@W))
    f=[];d=[];p=[];s=[]
    for reverse,(order,j,k,h) in enumerate([('PQ',u,v,z),('QP',v,u,w)]):
        M=t.pairs((x,u,v,z,w),reverse)
        f.extend(H(np.array([t.coeff(a,b) for o,a,b in fixed if o==order])@M))
        d.extend(H(np.array([t.coeff(a,b,True) for o,a,b in pairs if o==order])@M))
        y=np.array([[1,-a,-b,a*b] for o,a,b in shr if o==order])@np.stack((x,j,k,h))
        s.extend(H(y*y/np.sum(y*y,axis=1,keepdims=True)))
        for o,a,b in active:
            if order!=o:continue
            base,r,coef=phase.profile((x,u,v,z,w),C.target,a,b,reverse)
            p.extend(H(base+np.array(blend)[:,None]*coef*r))
    return dict(fixed=np.array(f),deph=np.array(d),adaptive=np.array(p),shrink=np.array(s))
def job(j):
    i,start=j;name,d,bits=truth.CASES[i];g=Grid(d,bits);W=truth.continuous_weights(name,g).mean(0)
    arr=[]
    for r in sc.read('final_test.json')[96*i+start:96*i+start+12]:
        X=truth.data(name,g,r['n'],r['seed'])
        arr.append(scoring(t.make(g,X,1.),W))
    return {k:np.stack([a[k] for a in arr]) for k in grid()}
def report(res):
    choice={}
    for k,v in grid().items():
        y=res[k].mean(0);j=np.argmin(y);choice[k]=v[j]
        print(k,v[j],y[j])
        if k=='deph':
            h=min((y[i],z) for i,z in enumerate(v) if 0. in z[1:])
            print('single',h);choice['single']=h[1]
    choice['primary']=min(('fixed','adaptive'),key=lambda k:res[k].mean(0).min())
    print('primary',choice['primary'])
    return choice
if __name__=='__main__':
    if '--read' in sys.argv:report(np.load('refine.npz'));sys.exit()
    start=time.perf_counter();parts=[]
    with ProcessPoolExecutor(max_workers=7) as pool:
        for x in pool.map(job,[(i,k) for i in range(6) for k in range(0,96,12)]):
            parts.append(x)
            if len(parts)%8==0:print(len(parts)*12,time.perf_counter()-start,flush=True)
    result={k:np.concatenate([a[k] for a in parts]) for k in grid()};choice=report(result)
    if '--save' in sys.argv:
        np.savez_compressed('refine.npz',**result);Path('refine.json').write_text(json.dumps(choice))
    else:
        for k,a in np.load('refine.npz').items():np.testing.assert_allclose(a,result[k],atol=1.e-12)
