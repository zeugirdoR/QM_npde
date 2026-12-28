"""A readout sensitivity study and a paired comparison with the previous estimator."""
from pathlib import Path
import json
from math import sqrt
import numpy as np
from scipy.stats import t
from concurrent.futures import ProcessPoolExecutor
import os
import truth,collective,transient as tr
from results import read
from roots import Grid
SS=(2**16,2**18,2**20,2**22,2**24)
REPEAT=8

def one(job):
    r,w=job
    g=Grid(r['d'],r['bits']);seed=r['seed']
    X=truth.data(r['law'],g,r['N'],seed)
    n=g.counts(X)
    old=collective.fit(g,X)
    trial=dict(seed=seed,law=r['law'],N=r['N'],earlier=truth.assess(old,w)['H'])
    rng=np.random.default_rng(seed+77)
    for key,name in [(r['rule'],'exact'),(r['sampled_info']['rule'],'finite')]:
        seq=tr.schedule(g,n,key);p=tr.propagate(g,seq)**2
        p/=p.sum()
        H=float(np.sqrt(1-w.mean(0)@np.sqrt(p)))
        assert abs(H-r['scores']['ordered' if name=='exact' else 'sampled_ideal']['H'])<1.e-10
        trial[name]={'ideal':H}
        for S in SS:
            values=rng.multinomial(S,p,size=REPEAT)
            assert np.all(values.sum(axis=1)==S)
            h=np.sqrt(1-np.sqrt(values/S)@w.mean(0))
            trial[name][str(S)]=float(h.mean())
    return trial

def summarize(rows,raw):
    main=[x for x in raw if x['cohort']=='main']
    assert [r['seed'] for r in main]==[r['seed'] for r in rows]
    prev=np.array([x['earlier'] for x in rows]);print('Previous equilibrium mean H',prev.mean())
    direct=np.array([x['scores']['direct']['H'] for x in main]);fast=np.array([x['scores']['fast']['H'] for x in main])
    def diff(d):
        z=d.reshape(8,-1);k=z.shape[1]
        v=z.var(axis=1,ddof=1)/k
        df=(k-1)*v.sum()**2/(v@v)
        hw=t.ppf(.975,df)*sqrt(v.sum())/8
        return (d.mean(),d.mean()-hw,d.mean()+hw)
    now=np.array([x['exact']['ideal'] for x in rows])
    print('Transient minus previous equilibrium difference, nominal limits, wins',diff(now-prev),sum(now<prev))
    print('Mode, final shots, mean H, paired difference vs broad direct with 95% interval, vs fast')
    for name in ('exact','finite'):
        for S in (*SS,'ideal'):
            a=np.array([r[name][str(S)] for r in rows])
            print(name,S,'%.8f'%a.mean(),('%.8f [%.8f,%.8f]'%diff(a-direct)),('%.8f [%.8f,%.8f]'%diff(a-fast)))
def run():
    raw=read();rows=[]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('JOBS',4))) as exe:
        for l,d,b in truth.CASES[:4]:
            w=truth.continuous_weights(l,Grid(d,b))
            jobs=[(x,w) for x in raw if x['law']==l]
            rows.extend(exe.map(one,jobs,chunksize=2))
            print('Finished',l,flush=True)
    Path('readout.json').write_text(json.dumps(rows,indent=1))
    summarize(rows,raw)
if __name__=='__main__':run()
