"""Single-thread timing. Host lower-work scenarios exclude all QPU and transport time."""
import os
for v in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[v]='1'
from pathlib import Path
import sys,time,json,platform
from functools import lru_cache
import numpy as np
import cycle_gate,hierarchy as hh,run_cycle
import many,model,turns,experiment,cubic,truth,swap_gate,trials,study,combo,rewrite,fast_control
from timing import gray
NAMES=('selector','gradient','dephased','coherent','combined','dual','cubic','cached','host','dhost')
def bind(p):
    # One template reused for three copies, one vector of loading angles.
    v=[]
    for j in reversed(range(len(p).bit_length()-1)):
        x=p.reshape(-1,2,1<<j).sum(axis=2)
        a=2*np.arctan2(np.sqrt(x[:,1]),np.sqrt(x[:,0]))
        v.append(rewrite.W(a)[gray(len(a))]/np.sqrt(len(a)))
    return np.concatenate(v)
def trial(row,g,cycle=False):
    (u,sg),b,e,z,old=trials.config()
    L=2
    if cycle:
        cfg=run_cycle.options();u,sg=cfg["coherent"];z=cfg["combined"];L=hh.order(g)
    X,_=trials.sample(row['case'],g,row['n'],row['seed'])
    rng=np.random.default_rng(row['seed']+39751);Q=rng.random((1024,g.d))
    f=many.fit(X,g.bits);k=f.k;t=np.arcsin(np.sqrt(u));td=np.arcsin(b**.125)
    shots=g.M*4096
    cts=rng.multinomial(shots,hh.law(f.p,k,L,u,sg));dep=rng.multinomial(shots,f.law(b**.25,sg,'block'))
    times={h:[] for h in NAMES}
    check=np.array([v[1] for v in swap_gate._prepare(f.p) if v[0]=='ry'])
    assert np.max(abs(check-bind(f.p)))<1.e-12
    for j in range(8):
        for h in rng.permutation(NAMES):
            start=time.perf_counter_ns()
            if h=='selector':q=fast_control.fit(g,X)
            else:
                src=turns.source(g,X);p=src[2]
                if h=='gradient':q=p
                elif h=='coherent':q=hh.law(p,k,L,u,sg) if cycle else many.exact(p,k,u,sg)
                elif h=='dephased':q=(1-b)*p+b*many.product(p,k)
                elif h=='combined':q=hh.classical(p,k,L,*z) if cycle else combo.apply(p,k,*z)
                elif h=='dual':q=turns.Features(g,src).build(1.).shrink(.30,.20)
                elif h=='cubic':q=cubic.approx(rewrite.fit_source(g,src),*experiment.angles('coherent',g.d,old))
                else:
                    if h=='cached':params=bind(p)
                    elif h=='host':gates=cycle_gate.ops(p,k,t,sg,order=L)
                    elif h=='dhost':gates=cycle_gate.ops(p,k,td,sg,'block',order=L)
                    c=dep if h=='dhost' else cts
                    q=c/c.sum()
            values=model.query(g,q,Q)
            elapsed=(time.perf_counter_ns()-start)/1.e6
            if j:times[h].append(elapsed)
            assert len(values)==1024 and np.isfinite(values).all()
    inv=cycle_gate.inventory(hh.program(f,u,sg,L=L))
    assert inv['cx_equiv']==(L+1)*(g.M-2)+(16*(g.m+k)+32 if L==2 else 16*g.m+32*(L-1)*k+34)
    return dict(case=row['case'],n=row['n'],seed=row['seed'],ms=times,gates=inv,shots=shots)
def post(cycle=False):
    out=[]
    for m in [4,8,12,16,18,20]:
        k=m//2;rng=np.random.default_rng(m+6464);D=1<<m
        p=rng.exponential(size=D);p/=p.sum()
        L=1+k if cycle else 2
        row=dict(m=m,D=D,qubits=(L+1)*m+3+int(L>2))
        for key,fn in [('exact',lambda:hh.law(p,k,L,.25,-1) if cycle else many.exact(p,k,.25,-1)),('product',lambda:many.product(p,k)),('bind',lambda:bind(p))]:
            data=[]
            for j in range(8):
                start=time.perf_counter_ns();a=fn();elapsed=(time.perf_counter_ns()-start)/1.e6
                if j:data.append(elapsed)
            row[key]=data
        out.append(row)
    return out
def summary(rows):
    return {k:np.median([np.median(z['ms'][k]) for z in rows]) for k in NAMES}
def report(y):
    print(y['system'])
    for stress in (False,True):
        w=[r for r in y['rows'] if r['case'].startswith('sign')==stress]
        print('stress' if stress else 'standard',len(w))
        for k,v in summary(w).items():print(k,round(v,5))
        print('host cache slower than exact',sum(np.median(z['ms']['cached'])>np.median(z['ms']['coherent']) for z in w))
        print('qubits, CX equivalents per shot',sorted(set((z['gates']['width'],z['gates']['cx_equiv']) for z in w)))
    for r in y['scaling']:print(r['m'],r['D'],'exact product bind ms',*[np.median(r[k]) for k in ('exact','product','bind')])
if __name__=='__main__':
    cycle='--cycle' in sys.argv
    file='cycle_costs.json' if cycle else 'costs.json'
    if '--read' in sys.argv:report(study.read(file));sys.exit()
    rows=study.read('cycle_results.json' if cycle else 'trials.json')
    out=[trial(next(z for z in rows if z['n']==n and z['case']==c),many.Grid(d,b),cycle) for c,d,b in trials.CASES for n in truth.SIZES]
    y=dict(rows=out,system=[platform.platform(),platform.python_version(),np.__version__],scaling=post(cycle));report(y)
    if '--save' in sys.argv:Path(file).write_text(json.dumps(y))
    else:
        for r,z in zip(out,study.read(file)['rows'],strict=True):assert r['gates']==z['gates']
