"""Compress the same learned law in a different bit order, without retraining.

This is a representation test. It first computes the exact full probability
table. It is not being billed as an efficient gate simulation.
"""
from pathlib import Path
import json,numpy as np
import local,paired,tensor
from roots import Grid
CAPS=(2,4,8,16,32,48,64,80,96,128,192,256)
def compress(rows,archive):
    results=[]
    for row in rows:
        d=row['d'];g=Grid(d,2);seed=row['seed']
        X=paired.sample(d,seed)
        _,permutation,o=paired.reordered(g,X)
        gates=list(zip(local.route(g.m,d),archive[str(seed)]))
        p=local.root(local.forward(g,gates))**2
        q=np.empty_like(p);q[permutation]=p
        output={}
        for name,v in [('original',p),('reordered',q)]:
            x=np.sqrt(v)
            curves={}
            for cap in CAPS:
                h=paired.H(v,tensor.trunc(x,cap));curves[str(cap)]=h
                if cap>=1<<d:break
            assert h<1.e-10
            output[name]=curves
        results.append(dict(seed=seed,d=d,curve=output))
    return results
def report(r):
    for d in (2,4,6,8):
        z=[x for x in r if x['d']==d]
        for k in ('original','reordered'):
            for eps in (.01,.05):
                print('d',d,k,'at H<=',eps,'sufficient caps',[min(int(c) for c,h in x['curve'][k].items() if h<=eps) for x in z])
if __name__=='__main__':
    with np.load('pair_gates.npz') as data:r=compress(json.loads(Path('paired.json').read_text()),data)
    Path('reorder.json').write_text(json.dumps(r,indent=1));report(r)
