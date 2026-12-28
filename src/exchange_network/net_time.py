"""Single-thread CPU time from supplied observations to 1,024 density queries.

Run from this directory with python net_time.py --save or python net_time.py --read.
No device time is measured. The cached host path binds a fixed circuit template and
normalizes precomputed ideal counts. All pulse angles are data independent.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','GOTO_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS',
          'VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import json,platform,sys,time
from collections import defaultdict
from pathlib import Path
import numpy as np
from timing import gray
import rewrite,network as nw,network_gate as gate,fast_control,turns,model
import evaluate_net as ev,trials,study,truth,overlap as o

NAMES=('selector','pilot','dual','quad','net','deph','phase','root','pool','cached')
REPS=7
DATASETS=2
COUNTS_PER_CELL=4096

def bind(X):
    """Bind all signed loader Ry rotations in a cached Gray-code circuit."""
    X=np.asarray(X)
    k,D=X.shape
    rows=np.empty((k,D-1))
    # Signed final Ry angles. Earlier angle levels only use the prefix mass.
    z=X.reshape(k,-1,2)
    a=2*np.arctan2(z[:,:,1],z[:,:,0])
    n=D//2
    rows[:,n-1:2*n-1]=rewrite.W(a)[:,gray(n)]/np.sqrt(n)
    p=(X*X).reshape(k,n,2).sum(-1)
    while n>1:
        n//=2
        t=p.reshape(k,n,2)
        a=2*np.arctan2(np.sqrt(t[:,:,1]),np.sqrt(t[:,:,0]))
        rows[:,n-1:2*n-1]=rewrite.W(a)[:,gray(n)]/np.sqrt(n)
        p=t.sum(-1)
    return rows

def check_bind(X):
    ref=np.array([[z[1] for z in gate._loader(x,0) if z[0]=='ry'] for x in X])
    a=bind(X)
    assert a.shape==ref.shape
    err=float(np.max(abs(a-ref)))
    assert err<1.e-11
    return err

def run(key,X,g,Q,counts,cfg):
    if key=='selector':
        q=fast_control.fit(g,X)
    else:
        src=turns.source(g,X)
        p=src[2]
        if key=='pilot':
            q=p
        elif key=='dual':
            q=turns.Features(g,src).build(1.).shrink(*cfg['dual'])
        elif key=='quad':
            C=o.Cuts(p,o.split(g.d,g.bits))
            q=o.positive(p+.08**2*o.diag_phase2(C))
        else:
            N,_=nw.from_source(g,src)
            if key=='net':q=N.coherent(*cfg[key])
            elif key=='deph':q=N.dephased(*cfg[key])
            elif key=='phase':q=N.phase(*cfg[key])
            elif key=='root':q=N.pool(*cfg[key])
            elif key=='pool':q=N.pool(*cfg[key],False)
            elif key=='cached':
                parameters=bind(N.X)
                q=counts/counts.sum()
            else:
                raise KeyError(key)
    return model.query(g,q,Q),q

def bench(row,g):
    rng=np.random.default_rng(row['seed']+97547)
    cfg=ev.policy()
    X,W=trials.sample(row['case'],g,row['n'],row['seed'])
    Q=rng.random((1024,g.d))
    N=nw.fit(X,g.bits)
    err=check_bind(N.X)
    counts=rng.multinomial(COUNTS_PER_CELL*g.M,N.coherent(*cfg['net']))
    inv={k:gate.counts(g.m,len(N.X)-1,k=='deph') for k in ('net','deph')}
    assert inv['net']['ry']==N.X.shape[0]*(g.M-1)
    times={k:[] for k in NAMES}
    for rep in range(REPS+1):
        for key in rng.permutation(NAMES):
            start=time.perf_counter_ns()
            v,q=run(key,X,g,Q,counts,cfg)
            ms=(time.perf_counter_ns()-start)*1.e-6
            if rep:times[key].append(ms)
            else:
                assert len(v)==1024 and np.isfinite(v).all()
                if key!='cached':
                    H=np.sqrt(max(0.,1-np.sqrt(nw.law(q))@W.mean(0)))
                    assert abs(H-row['res'][key])<2.e-9,(row['case'],key,H,row['res'][key])
    return dict(case=row['case'],n=row['n'],seed=row['seed'],D=g.M,leaves=len(N.X)-1,
                max_bind_error=err,ms=times,inv=inv)

def med(rows):
    by=defaultdict(list)
    for r in rows:by[(r['case'],r['n'])].append(r)
    return {k:float(np.median([np.median([r['ms'][k] for r in w]) for w in by.values()])) for k in NAMES}

def main():
    rows=study.read('net_results.json')
    times=[]
    for name,d,b in trials.CASES:
        for n in truth.SIZES:
            w=[r for r in rows if r['case']==name and r['n']==n][:DATASETS]
            assert len(w)==DATASETS
            for r in w:
                times.append(bench(r,nw.Grid(d,b)))
    assert len(times)==len({r['seed'] for r in times})
    return dict(system=[platform.platform(),platform.python_version(),np.__version__],
        protocol=dict(datasets_per_stratum=DATASETS,reps=REPS,untimed_warmups=1,
            order='randomized each repetition',queries=1024,counts_per_cell=COUNTS_PER_CELL,
            aggregation='Median within family and sample size across all rows and repeats, then median across strata.',
            cached='Host only. Binds all loader parameters and normalizes precomputed counts. Excludes execution and device I/O.'),
        timings=times)

def report(data):
    print(data['system'])
    print(data['protocol'])
    print('Maximum Ry angle discrepancy',max(r['max_bind_error'] for r in data['timings']))
    for stress in (False,True):
        w=[r for r in data['timings'] if r['case'].startswith('sign')==stress]
        print('STRESS' if stress else 'ORDINARY',len(w),'datasets. Time in milliseconds.')
        for k,v in med(w).items():print(k,'%.6f'%v)
        for k in ('net','deph'):
            print(k,'(D, leaves, width, CX equivalent)',
                  sorted(set((r['D'],r['leaves'],r['inv'][k]['width'],r['inv'][k]['cx_equiv']) for r in w)))
        print('By sample size')
        for n in truth.SIZES:
            print(n,{k:round(v,5) for k,v in med([r for r in w if r['n']==n]).items()})

if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('net_time.json'));sys.exit()
    data=main()
    report(data)
    if '--save' in sys.argv:
        Path('net_time.json').write_text(json.dumps(data,indent=2)+'\n')
    else:
        for a,b in zip(data['timings'],study.read('net_time.json')['timings'],strict=True):
            assert a['inv']==b['inv'] and a['seed']==b['seed']
