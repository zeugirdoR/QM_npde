"""Fixed experiment grids. Aggregate the old root integrals exactly when coarsening."""
from functools import lru_cache
import numpy as np, trials, signed as sg, truth, study, s_test
from roots import Grid
CASES=[('curve',2,4),('chain',4,2),('mixture',4,2),('joint',6,1),('blocks',3,3),('bend',4,2),('sign4',4,1),('sign8',8,1)]
LARGE=[r for r in trials.CASES if r[1]*r[2]==12]
def grid(name,large=False):
    _,d,b=next(y for y in (trials.CASES if large else CASES) if y[0]==name)
    return Grid(d,b)
@lru_cache(None)
def projected(name):
    g=grid(name);old=grid(name,True)
    i=np.arange(old.M)
    t=sum((((i>>(old.bits*j))&(old.B-1))>>(old.bits-g.bits))<<(j*g.bits) for j in range(g.d))
    return np.stack([np.bincount(t,weights=w,minlength=g.M) for w in np.load('weights_'+name+'.npy')])*np.sqrt(g.M/old.M)
def data(row,folds=8):
    name=row['case'];large=row.get('part')=='large';g=grid(name,large)
    X,W=trials.sample(name,g,row['n'],row['seed'])
    if not large and not name.startswith('sign'):W=projected(name)
    return g,X,W,sg.split(g,X,folds=folds)
def jobs(part):
    large=part=='large'
    base={'main':16311475816,'rep':17411488930,'large':18162910112}[part]
    return [dict(case=name,n=n,part=part,seed=base+i*1000000+n+601*j) for i,(name,d,b) in enumerate(LARGE if large else CASES)
            for n in truth.SIZES for j in range(2 if large else 24)]
