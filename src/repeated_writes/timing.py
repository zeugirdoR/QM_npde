"""End-to-end CPU workload from X to 1024 density queries. No device time charged."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import sys,time,json,platform
from pathlib import Path
from collections import Counter
from functools import lru_cache
import numpy as np,rewrite as r,study as sc,turns as tr,truth,estimator as old,cubic,model,rewrite_gate,chip
from experiment import angles
@lru_cache(None)
def gray(n):
    a=np.arange(n);return a^(a>>1)
def bind(g,s,spec):
    # Cache the wire topology. Bind numeric rotation parameters only, including zero angles.
    tables=[]
    for j in reversed(range(g.m)):
        m=s.reshape(-1,2,1<<j);h=np.einsum('ijk,ijk->ij',m,m)
        phi=2*np.arctan2(np.sqrt(h[:,1]),np.sqrt(h[:,0]))
        tables.append(r.W(phi)[gray(len(phi))]/np.sqrt(len(phi)))
    a=np.stack([2*u*mask for frame,mask,i,axis,u in spec])
    tables.append((r.W(a)[:,gray(g.M)]/np.sqrt(g.M)).ravel())
    return np.concatenate(tables)
def wiredepth(ops):
    clocks=Counter()
    for gate,*params in ops:
        if gate in ('ry','cu1','u1'):params=params[1:]
        k=max(clocks[j] for j in params)+1
        for j in params:clocks[j]=k
    return max(clocks.values())
NAMES=['pilot','gradient','dual','overlap','shrink','cubic','coherent','dephased','instant','bound','host','dhost']
def one(row,g,cohort,choice):
    seed=row['seed'];X=truth.data(row['case'],g,row['n'],seed)
    rng=np.random.default_rng(seed+61531);Q=rng.random((1024,g.d))
    L=16384*g.M;params={k:angles(k,g.d,choice) for k in choice}
    f0=r.learn(X,g.bits)
    counts=rng.multinomial(L,f0.exact(*params['coherent']))
    dc=rng.multinomial(L,f0.dephased(*params['dephased']))
    W=np.load('weights_'+row['case']+'.npy')
    times={k:[] for k in NAMES};inventory={};dep={}
    for rep in range(8):
        for k in rng.permutation(NAMES):
            start=time.perf_counter_ns()
            if k=='pilot':p=model.pilot(g,X)[1]
            elif k=='gradient':p=tr.source(g,X)[2]
            elif k in ('dual','overlap'):
                plan=old.setup(g,X).build(1.)
                p=plan.shrink(.30,.20) if k=='dual' else old.classical(plan)
            else:
                f=r.learn(X,g.bits)
                if k=='coherent':p=f.exact(*params[k])
                elif k=='dephased':p=f.dephased(*params[k])
                elif k=='shrink':p=r.shrink(g,f.s,f.specs(*params[k]))
                elif k=='cubic':p=cubic.approx(f,*params['coherent'])
                else:
                    isdep=k=='dhost';c=dc if isdep else counts
                    spec=f.specs(*params['dephased' if isdep else 'coherent'])
                    if k=='bound':pars=bind(g,f.s,spec)
                    elif k!='instant':ops=rewrite_gate.ops(g,f.s*f.s,spec,isdep)
                    if c.shape!=(g.M,) or c.min()<0 or sum(c.shape)==0 or c.sum()!=L:raise ValueError
                    p=c/L
            y=model.query(g,p,Q)
            elapsed=(time.perf_counter_ns()-start)*1.e-6
            if rep:times[k].append(elapsed)
            assert len(y)==1024 and min(y)>=0
            if k in ('host','dhost'):
                if not rep:
                    inventory[str(k)]=dict(Counter(u[0] for u in ops));dep[str(k)]=wiredepth(ops)
                    assert inventory[str(k)]['cx']==g.M-2+len(spec)*(g.M+2)+g.d*(2+6*g.d*(g.bits//2))+(len(spec)-1)*isdep
                del ops
            elif k=='bound':
                if not rep:
                    raw=np.array([v[1] for v in rewrite_gate.ops(g,f.s*f.s,spec,False) if v[0]=='ry'])
                    actual=pars[abs(pars)>1e-12]
                    assert np.max(abs(actual-raw[abs(raw)>1e-12]))<1e-11
            elif k!='instant':
                expected=cohort['res'][k] if k=='cubic' else row['res'][k]
                assert abs(truth.assess(p,W)['H']-expected)<1e-9
    print(row['case'],row['n'],np.round([np.median(times[k]) for k in NAMES],3),flush=True)
    return dict(case=row['case'],n=row['n'],seed=seed,D=g.M,d=g.d,shots=L,times=times,inventory=inventory,depth=dep)
def report(rows):
    arr=np.array([[np.median(r['times'][k]) for k in NAMES] for r in rows])
    for k,v in zip(NAMES,arr.T):print(k,'median ms',np.median(v),'range',min(v),max(v),'faster than host',sum(v<arr[:,NAMES.index('host')]),'faster than bound',sum(v<arr[:,NAMES.index('bound')]))
    for k in ('host','dhost'):
        x=[sum(r['inventory'][k].values()) for r in rows];y=[r['depth'][k] for r in rows];z=[r['inventory'][k]['cx'] for r in rows]
        print(k,'gates min median max, depth, CX',*[np.percentile(w,[0,50,100]) for w in (x,y,z)],'median total',np.median(np.array(x)*np.array([r['shots'] for r in rows])))
if __name__=='__main__':
    if '--read' in sys.argv:report(sc.read('timing.json'));sys.exit()
    print(platform.platform(),platform.python_version(),NAMES)
    rows=sc.read('results.json');cub={u['seed']:u for u in sc.read('cubic.json')};choice=sc.read('choice.json')
    out=[]
    for i,(name,d,b) in enumerate(truth.CASES):
        g=r.Grid(d,b)
        for n in truth.SIZES:
            z=next(u for u in rows if u['case']==name and u['n']==n)
            out.append(one(z,g,cub[z['seed']],choice))
    report(out)
    if '--save' in sys.argv:Path('timing.json').write_text(json.dumps(out,separators=(',',':')))
    else:
        for a,b in zip(out,sc.read('timing.json')):assert a['inventory']==b['inventory'] and a['depth']==b['depth']
