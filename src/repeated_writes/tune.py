"""Calibration on every sixth observation set of an earlier release. No fresh tests used."""
import numpy as np, truth, study as sc, rewrite as r, sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
STRENGTH=(0.,.35,.70,1.05,1.40,1.75,2.10)
SHRINK=(0.,.125,.25,.50,.75,1.,1.5)
GRID=list(product(STRENGTH,repeat=2));SH=list(product(SHRINK,repeat=2))
METHODS=('coherent','dephased','independent','shrink')
def candidates(f):
    g=f.g;d=g.d
    dep=r.reflect(g,f.s,f.specs(1.,1.))
    scores=[]
    for (a,b),(u,v) in zip(GRID,SH):
        a/=np.sqrt(d);b/=np.sqrt(d)
        q=f.exact(a,b)
        z=r.combine(dep,a,b)
        p=f.exact(a,b,axis='local')
        t=r.shrink(g,f.s,f.specs(u/d,v/d))
        yield q,z,p,t
def job(task):
    i,half=task
    name,d,b=truth.CASES[i];g=r.Grid(d,b)
    w=truth.continuous_weights(name,g).mean(0)
    seeds=[z for z in sc.read('development.json') if z['case']==name][::6][half::2]
    a=[]
    for z in seeds:
        f=r.learn(truth.data(name,g,z['n'],z['seed']),b)
        mat=[[np.sqrt(max(0,1-w@np.sqrt(p))) for p in row] for row in candidates(f)]
        a.append(mat)
    return np.stack(a)
def pick(Y,verbose=False):
    mean=Y.mean(0);choice={}
    for j,k in enumerate(METHODS):
        grid=SH if k=='shrink' else GRID
        vals=sorted((val,grid[i]) for i,val in enumerate(mean[:,j]))
        choice[k]=list(vals[0][1])
        if verbose:print(k,vals[:4])
    return choice
if __name__=='__main__':
    if '--read' in sys.argv:pick(np.load('coarse.npy'),True);sys.exit()
    tic=time.perf_counter()
    with ProcessPoolExecutor(max_workers=10) as pool:
        tasks=list(product(range(len(truth.CASES)),range(2)))
        futures=[pool.submit(job,task) for task in tasks]
        arrays=[]
        for t,f in zip(tasks,futures):
            arrays.append(f.result());print(t,time.perf_counter()-tic,flush=True)
    Y=np.concatenate(arrays);choice=pick(Y,True);print(Y.shape)
    if '--save' in sys.argv:
        np.save('coarse.npy',Y);Path('coarse.json').write_text(json.dumps(choice,indent=1))
    else:
        assert choice==sc.read('coarse.json')
        np.testing.assert_allclose(Y,np.load('coarse.npy'),rtol=0,atol=1e-9)
