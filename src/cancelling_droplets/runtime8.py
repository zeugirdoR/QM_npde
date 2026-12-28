"""Measure both orientations of the equal-weight mixture, including the same query endpoint."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
from time import perf_counter_ns
import numpy as np,json,sys
import eighth,study as sc,truth,fourth as m,fast_gate,runtime4
def bench():
    rows=sc.read('eighth.json');t,eta=sc.read('choice8.json')
    methods=['exact','poly8','cached','host']
    out=[]
    for name,d,b in truth.CASES:
        g=m.Grid(d,b);W=np.load('weights_'+name+'.npy')
        for n in truth.SIZES:
            row=next(v for v in rows if v['case']==name and v['n']==n)
            seed=row['seed'];X=truth.data(name,g,n,seed);rng=np.random.default_rng(seed+78636)
            Q=rng.random((1024,d));L=g.M*16384
            f=m.learn(X,b)
            N=rng.binomial(L,.5);x=rng.multinomial(N,f.law(t));y=rng.multinomial(L-N,f.law(t,orient=-1))
            times={k:[] for k in methods}
            for i in range(8):
                for k in rng.permutation(methods):
                    start=perf_counter_ns()
                    f=m.learn(X,b)
                    if k=='exact':q=eighth.even(f,t)
                    elif k=='poly8':q=m.normalize_positive(f.s**2+eta*eighth.response(f))
                    else:
                        if k=='cached':
                            u=runtime4.bind(f,t)
                            v=np.array([p[4] for p in f.spec(t,orient=-1)])
                        else:ops=[fast_gate.ops(f,t,o) for o in (-1,1)]
                        q=(x+y)/L
                    vals=f.query(Q,q)
                    elapsed=(perf_counter_ns()-start)*1.e-6
                    if i:times[k].append(elapsed)
                    if k=='host':del ops
                    if k in ('exact','poly8'):assert abs(truth.assess(q,W)['H']-row['res']['eighth' if k=='exact' else 'poly8'])<1.e-10
                    assert len(vals)==1024 and abs(sum(q)-1)<1e-10
            out.append(dict(case=name,n=n,seed=seed,times=times))
    return out
def report(rows):
    for k in rows[0]['times']:print(k,'median',np.median([np.median(z['times'][k]) for z in rows]))
if __name__=='__main__':
    rows=sc.read('runtime8.json') if '--read' in sys.argv else bench()
    report(rows)
    if '--save' in sys.argv:Path('runtime8.json').write_text(json.dumps(rows,separators=(',',':')))
