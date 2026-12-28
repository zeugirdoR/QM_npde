"""Paired ordinary-row benchmark. Population integration is outside all fit paths."""
import numpy as np
import sys
FIRST='--first' in sys.argv
import scipy,platform,time,json
from pathlib import Path
from roots import Grid
import truth,fast_control,classic,droplet
from dataclasses import dataclass

SHOTS=4096
KEYS=('hist','collision','shots','forest','grid')
@dataclass
class Full:
    g:Grid
    q:np.ndarray
    @property
    def size(self):return len(self.q)
    def pdf(self,X):return self.g.M*self.q[self.g.labels(X)]

def fit(k,g,X,seed):
    if k=='forest':return classic.fit(X,g.bits)
    if k=='grid':return Full(g,fast_control.fit(g,X))
    return droplet.fit(X,g.bits,k,SHOTS,seed+35,expanded=not FIRST)

def cells(g):
    return (((np.arange(g.M)[:,None]>>(np.arange(g.d)*g.bits))&(g.B-1))+.5)/g.B

def trial(g,law,n,seed,W,reps=3):
    X=truth.data(law,g,n,seed);rng=np.random.default_rng(seed+51)
    queries=rng.random((1024,g.d))
    times={k:[] for k in KEYS};heads={};out={}
    for i in range(reps):
        for k in rng.permutation(KEYS):
            t0=time.perf_counter_ns();m=fit(k,g,X,seed);t1=time.perf_counter_ns()
            a=m.pdf(queries);t2=time.perf_counter_ns()
            times[k].append([(t1-t0)*1e-6,(t2-t1)*1e-6,(t2-t0)*1e-6])
            if k in heads:assert np.max(abs(heads[k]-a))<1e-9
            heads[k]=a;out[k]=m
    # Population scoring and cross-checks use the small, exhaustive grid, never passed to a fit.
    pts=cells(g);prob={};stats={}
    for k,m in out.items():
        p=m.pdf(pts)/g.M;prob[k]=p
        fit_ms,batch_ms,total_ms=map(float,np.median(times[k],axis=0))
        stats[k]=dict(**truth.assess(p,W),fit_ms=fit_ms,batch_ms=batch_ms,ms=total_ms,size=int(m.size))
        if isinstance(m,droplet.Model):
            stats[k].update(rules=m.rules,resources=m.resources)
    twin=fit('countshots',g,X,seed)
    diff=float(max(abs(prob['hist']-prob['collision'])))
    tied=float(max(abs(prob['shots']-twin.pdf(pts)/g.M)))
    assert diff<1e-10 and tied<1e-10
    assert out['collision'].rules==out['hist'].rules and out['shots'].rules==twin.rules
    return dict(seed=seed,law=law,N=n,d=g.d,bits=g.bits,stats=stats,clocks=times,err=diff,shot_err=tied)
def run():
    print(platform.python_version(),np.__version__,scipy.__version__,'compiled',droplet.native,flush=True)
    rows=[]
    for j,(law,d,b) in enumerate(truth.CASES[:4]):
        g=Grid(d,b);W=truth.continuous_weights(law,g)
        for n in truth.SIZES:
            trial(g,law,n,729534,W,1)
            for i in range(32):
                seed=(721000000 if FIRST else 835000000)+j*1000000+n+100*i
                r=trial(g,law,n,seed,W);rows.append(r)
            Path('first/results.json' if FIRST else 'results.json').write_text(json.dumps(rows,indent=1))
            print(law,n,len(rows),flush=True)
if __name__=='__main__':run()
