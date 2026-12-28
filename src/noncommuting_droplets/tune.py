"""Global, independent tuning of two pulses, dephasing, ordered shrinkage, and commutator."""
import numpy as np,study as sc,truth,turns as t
from roots import Grid
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import time,json,sys
K=(.0625,.25,1.,4.)
A=(0.,.125,.25,.5,.75,1.,1.25,np.pi/2,2.,2.5,np.pi)
SH=(0.,.03125,.0625,.125,.25,.5,.75,1.)
LP=(0.,.125,.25,.5,.75,1.,1.25,np.pi/2)
ANGLES=[(a,b) for a in A for b in A]
COH=[(a,b) for a,b in ANGLES if a!=0 and b!=0]+[(a,-b) for a,b in ANGLES if a!=0 and b!=0]
SHR=[(a,b) for a in SH for b in SH]
AW=np.array([t.coeff(a,b) for a,b in COH]);AD=np.array([t.coeff(a,b,True) for a,b in ANGLES])
ST=np.array([[1,-a,-b,a*b] for a,b in SHR])
def options():
    return dict(pair=COH,reverse=COH,deph=ANGLES,rev_deph=ANGLES,shrink=SHR,loop=LP,tilted=LP)
def scoreall(E,W):
    out={}
    def H(p):
        assert np.min(p)>-1e-10
        return np.sqrt(np.maximum(0.,1.-np.sqrt(np.maximum(0.,p))@W))
    for kappa in K:
        C=E.build(kappa);inf=C.info()
        x,u,v,z,w=inf;sgn=1. if (C.target-x)@(w-z)>=0 else -1.
        for reverse in (False,True):
            M=t.pairs(inf,reverse)
            out.setdefault('reverse' if reverse else 'pair',[]).append(H(AW@M))
            out.setdefault('rev_deph' if reverse else 'deph',[]).append(H(AD@M))
        y=ST@np.stack((x,u,v,z));out.setdefault('shrink',[]).append(H(y*y/np.sum(y*y,axis=1,keepdims=True)))
        for key,tilt in [('loop',0.),('tilted',np.pi/4)]:
            out.setdefault(key,[]).append(H(np.stack([C.law(C.loop(a,sgn),tilt) for a in LP])))
    return {k:np.stack(v) for k,v in out.items()}
def job(work):
    i,j=work;name,d,bits=truth.CASES[i];g=Grid(d,bits);W=truth.continuous_weights(name,g).mean(0)
    vals=[];rows=sc.read('final_test.json')[i*96+j:i*96+j+12]
    for r in rows:
        X=truth.data(name,g,r['n'],r['seed']);E=t.Features(g,t.source(g,X))
        assert abs(np.sqrt(1.-E.s@W)-r['res']['gradient'])<1.e-10
        vals.append(scoreall(E,W))
    return {k:np.sum([v[k] for v in vals],0) for k in vals[0]}
def report(means):
    result={}
    for key,grid in options().items():
        a=means[key];i,j=np.unravel_index(a.argmin(),a.shape)
        result[key]=[K[i],grid[j]]
        print(key,result[key],a[i,j], 'min by kappa',a.min(1))
    print('input',means['loop'][0,0])
    return result
if __name__=='__main__':
    if '--read' in sys.argv:report(np.load('tune.npz'));sys.exit()
    tic=time.perf_counter();arr=[]
    with ProcessPoolExecutor(max_workers=7) as pool:
        for v in pool.map(job,[(i,j) for i in range(6) for j in range(0,96,12)]):
            arr.append(v)
            if len(arr)%8==0:print('Scored',12*len(arr),'elapsed',time.perf_counter()-tic,flush=True)
    means={k:np.sum([v[k] for v in arr],0)/576 for k in arr[0]}
    choice=report(means)
    if '--save' in sys.argv:
        np.savez_compressed('tune.npz',**means);Path('choice.json').write_text(json.dumps(choice))
    else:
        prior=np.load('tune.npz')
        for k in means:assert np.max(abs(prior[k]-means[k]))<1e-10
