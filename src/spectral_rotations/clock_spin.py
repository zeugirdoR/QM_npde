"""Single-thread timing of raw-observation to 1024-query workloads."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import time,platform,sys,numpy as np,json
from pathlib import Path
import rotations as rot, model,turns,study,truth,evaluate,trials,strict_gate,spin_gate,fast_control
from train_spin import sequence
from timing import gray
import rewrite
NAMES=['selector','source','small','phase2','direct','phase','dual','returned','mix','cached','host','strict_host','return_host','mix_host']
def bind(p):
    # Cached loader reused on both original registers and across reflection calls.
    v=[]
    for j in reversed(range(len(p).bit_length()-1)):
        x=p.reshape(-1,2,1<<j).sum(axis=2)
        a=2*np.arctan2(np.sqrt(x[:,1]),np.sqrt(x[:,0]))
        v.append(rewrite.W(a)[gray(len(a))]/np.sqrt(len(a)))
    return np.concatenate(v)
def phase_proxy(p,k,t):
    X=np.sqrt(p.reshape(-1,1<<k).T);rho=X@X.T;Y=rho@X
    q=np.maximum(0.,p+t**2*(Y*Y-X*(rho@Y)).T.ravel())
    return q/q.sum()
def bench(r,g):
    d=g.d;n=rot.length(d);k=g.bits*(d//2);cfg=evaluate.config()
    X,_=trials.sample(r['case'],g,r['n'],r['seed']);rng=np.random.default_rng(852358+r['seed'])
    Q=rng.random((1024,g.d));t=cfg['phase'];a,b=cfg['small'][0]/np.sqrt(n),cfg['small'][1]
    seq=sequence(d,cfg['walk']);ret=sequence(d,(cfg['return'],seq[1][1]));mix=sequence(d,cfg['mix'])
    f=rot.fit(X,g.bits);R=f.spectrum();L=g.M*4096
    host=dict(host=R.walk(seq),strict_host=R.phase(t),return_host=R.deph(ret,'return'),mix_host=R.deph(mix,'mix'))
    counts={key:rng.multinomial(L,v) for key,v in host.items()};counts['cached']=counts['host']
    elapsed={name:[] for name in NAMES}
    assert np.max(abs(bind(f.p)-np.array([v[1] for v in spin_gate._prepare(f.p) if v[0]=='ry'])))<1.e-12
    assert abs(phase_proxy(f.p,k,t)-R.phase2(t*t)).max()<1e-12
    for j in range(8):
        for name in rng.permutation(NAMES):
            gates=None
            begin=time.perf_counter_ns()
            if name=='selector':q=fast_control.fit(g,X)
            else:
                src=turns.source(g,X);p=src[2]
                if name=='source':q=p
                elif name=='small':q=rot.small(p,k,n,a,b)
                elif name=='phase2':q=phase_proxy(p,k,t)
                elif name=='direct':q=rot.direct(p,k,seq)
                elif name=='phase':q=rot.Spectrum(p,k).phase(t)
                elif name=='dual':q=turns.Features(g,src).build(1.).shrink(.30,.20)
                elif name=='returned':q=rot.Spectrum(p,k).deph(ret,'return')
                elif name=='mix':q=rot.Spectrum(p,k).deph(mix,'mix')
                else:
                    if name=='cached':v=bind(p)
                    elif name=='host':gates=spin_gate.ops(p,k,seq)
                    elif name=='strict_host':gates=strict_gate.ops(p,k,t)
                    elif name=='return_host':gates=spin_gate.ops(p,k,ret,'return')
                    elif name=='mix_host':gates=spin_gate.ops(p,k,mix,'mix')
                    c=counts[name];q=c/c.sum()
            values=model.query(g,q,Q)
            dt=(time.perf_counter_ns()-begin)/1.e6
            if j:elapsed[name].append(dt)
            assert len(values)==1024 and np.isfinite(values).all()
    inv={key:spin_gate.inventory(f.program(s,mode)) for key,s,mode in [('walk',seq,'none'),('return',ret,'return'),('mix',mix,'mix')]}
    inv['phase']=strict_gate.inventory(f.phase_program(t))
    assert inv['walk']['cx_equiv']==2*n*(g.M-2)+14*k*n+12*(g.m-1)*(n-1)
    assert inv['return']['cx_equiv']==inv['walk']['cx_equiv']+n-1
    rr=1<<k
    assert inv['phase']['cx_equiv']==2*(g.M-2)+(2*rr*(rr-1) if k>1 else 0)+2*(rr-2)+6*k
    return dict(case=r['case'],seed=r['seed'],n=r['n'],ms=elapsed,inv=inv)
def med(rows):return {key:float(np.median([np.median(r['ms'][key]) for r in rows])) for key in NAMES}
def report(result):
    print(result['platform'])
    for stress in (False,True):
        w=[r for r in result['timings'] if r['case'].startswith('sign')==stress]
        print('STRESS' if stress else 'STANDARD')
        for k,v in med(w).items():print(k,round(v,5))
        for k in ('walk','phase','return','mix'):
            print(k,'qubits and CNOT equivalents',sorted(set((r['inv'][k]['width'],r['inv'][k]['cx_equiv']) for r in w)))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('spin_costs.json'));sys.exit()
    w=study.read('spin_results.json')
    result=dict(platform=[platform.platform(),platform.python_version(),np.__version__],timings=[bench(next(r for r in w if r['n']==n and r['case']==c),rot.many.Grid(d,b)) for c,d,b in trials.CASES for n in truth.SIZES])
    report(result)
    if '--save' in sys.argv:Path('spin_costs.json').write_text(json.dumps(result))
    else:
        for a,b in zip(result['timings'],study.read('spin_costs.json')['timings'],strict=True):assert a['inv']==b['inv']
