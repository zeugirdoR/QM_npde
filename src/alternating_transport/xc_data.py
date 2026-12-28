"""Same observations, two output resolutions. Truth weights never enter a test fit."""
from functools import lru_cache
from roots import Grid
import numpy as np,trials,truth
CASES=[('curve',2,3),('chain',4,1),('mixture',4,1),('joint',6,1),('blocks',3,2),('bend',4,1),('sign4',4,1),('sign6',6,1)]
SIZES=(256,4096,65536)
def jobs(part,fine=False):
    base={'dev':63252071137,'main':65542133789,'repeat':68810290945}[part]
    cases=(trials.CASES[:7]+[("sign6",6,1),("sign12",12,1)]) if fine else CASES
    return [dict(part=part,case=name,d=d,b=b,n=n,seed=base+idx*1000000+2*n+4783*j,fine=fine)
            for idx,(name,d,b) in enumerate(cases) if not(part=='dev' and name.startswith('sign'))
            for n in SIZES for j in range(8 if part=='dev' else 16)]
@lru_cache(None)
def weights(name,d,b):
    _,_,bits=next(c for c in trials.CASES if c[0]==name)
    g=Grid(d,b);old=Grid(d,bits);w=np.load('weights_'+name+'.npy')
    if b==bits:return w
    i=np.arange(old.M)
    t=sum((((i>>(bits*j))&(old.B-1))>>(bits-b))<<(b*j) for j in range(d))
    return np.stack([np.bincount(t,weights=u,minlength=g.M) for u in w])*np.sqrt(g.M/old.M)
def data(r):
    g=Grid(r['d'],r['b']);k=r['case']
    if k.startswith('sign'):x,w=trials.sample(k,g,r['n'],r['seed'])
    else:x,w=truth.data(k,g,r['n'],r['seed']),weights(k,g.d,g.bits)
    return g,x,w
def check():
    import json
    from pathlib import Path
    bags=[jobs('dev'),jobs('main',True),jobs('repeat',True)]
    used=[r['seed'] for group in bags for r in group]
    assert len(set(used))==len(used) and not set(used)&set(json.loads(Path('xc_excluded.json').read_text()))
    for small in jobs('main')[:2]+jobs('main')[54:56]+jobs('main')[201:203]:
        big=next(r for r in bags[1] if r['seed']==small['seed'])
        assert np.array_equal(data(small)[1],data(big)[1])
    print('distinct development and test seeds:',len(used))
if __name__=='__main__':check()
