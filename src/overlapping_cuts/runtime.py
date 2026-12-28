"""Raw observations to 1,024 density queries. Never interpret a host timing as device time."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[name]='1'
import time,sys,json,platform
from pathlib import Path
import numpy as np
import benchmark as ev,overlap as o,trials,study,truth,model,turns,rotations as old,fast_control
import cut_gate,phase_gate,rewrite
from timing import gray
NAMES=('selector','pilot','phase2','noise2','small','walk','phase','phase_noise','returned','mix','onewalk','dual','cached','host','phase_host','return_host')
def bind(p):
    out=[]
    for j in reversed(range(len(p).bit_length()-1)):
        x=p.reshape(-1,2,1<<j).sum(axis=2)
        a=2*np.arctan2(np.sqrt(x[:,1]),np.sqrt(x[:,0]))
        out.append(rewrite.W(a)[gray(len(a))]/np.sqrt(len(a)))
    return np.concatenate(out)
def bench(r,g):
    d=g.d;cfg=ev.policy();a,b=cfg['walk'];t=cfg['phase'];n=old.length(d);bits=o.split(g.d,g.bits)
    X,_=trials.sample(r['case'],g,r['n'],r['seed']);rng=np.random.default_rng(r['seed']+97547);Q=rng.random((1024,g.d))
    f=o.fit(X,g.bits);R=f.cuts;L=g.M*4096
    counts={k:rng.multinomial(L,val) for k,val in {'host':R.walk(a,b),'phase_host':R.phase(t),'return_host':R.recorded(cfg['returned'])}.items()}
    counts['cached']=counts['host']
    seq=R.seq(a,b);ret=R.seq(cfg['returned'],b);phase=R.pseq(t)
    assert np.max(abs(bind(f.p)-np.array([x[1] for x in cut_gate._prepare(f.p) if x[0]=='ry'])))<1e-12
    times={key:[] for key in NAMES}
    for j in range(8):
        for key in rng.permutation(NAMES):
            gates=None;C=None
            start=time.perf_counter_ns()
            if key=='selector':q=fast_control.fit(g,X)
            else:
                src=turns.source(g,X);p=src[2]
                if key=='pilot':q=p
                elif key=='dual':q=turns.Features(g,src).build(1.).shrink(.30,.20)
                elif key=='onewalk':q=old.direct(p,g.bits*(d//2),old.schedule(n,.075/np.sqrt(n),7*np.pi/16))
                elif key in counts:
                    if key=='cached':angles=bind(p)
                    elif key=='host':gates=cut_gate.ops(p,seq)
                    elif key=='return_host':gates=cut_gate.ops(p,ret,'return')
                    elif key=='phase_host':gates=phase_gate.ops(p,phase)
                    c=counts[key];q=c/c.sum()
                else:
                    C=o.Cuts(p,bits)
                    if key=='walk':q=C.walk(a,b)
                    elif key=='phase':q=C.phase(t)
                    elif key=='returned':q=C.recorded(cfg['returned'])
                    elif key=='mix':q=o.mix(C.word_table(),*cfg['mix'])
                    elif key=='phase_noise':q=C.phase_noise(cfg['phase_noise'])
                    elif key=='small':q=o.w2(p,C.walk2(),*cfg['small'])
                    elif key=='phase2':q=o.positive(p+cfg['phase2']**2*C.phase2())
                    elif key=='noise2':q=o.positive(p+cfg['noise2']**2*o.diag_phase2(C))
            v=model.query(g,q,Q)
            dt=(time.perf_counter_ns()-start)*1.e-6
            if j:times[key].append(dt)
            assert np.isfinite(v).all() and len(v)==1024
    inv={k:cut_gate.inventory(f.program(a,b,k)) for k in ('none','return','mix')}
    inv['phase']=phase_gate.inventory(f.phase_program(t))
    assert inv['none']['cx_equiv']==6*(g.M-2)+28*g.m+24*(g.m-1)
    assert inv['phase']['cx_equiv']==g.M-2+sum(min((g.M//s)**2-2,3*s*(g.M//s-2)) for s in R.x.shape)
    return dict(case=r['case'],n=r['n'],seed=r['seed'],ms=times,inv=inv)
def med(w):
    return {k:np.median([np.median(r['ms'][k]) for r in w]) for k in NAMES}
def report(y):
    print(y['system'])
    for stress in (False,True):
        w=[r for r in y['timings'] if r['case'].startswith('sign')==stress]
        print('STRESS' if stress else 'ORDINARY')
        for k,v in med(w).items():print(k,round(v,4))
        for k in w[0]['inv']:
            print(k,'width and CX',sorted(set((r['inv'][k]['width'],r['inv'][k]['cx_equiv']) for r in w)))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('times.json'));sys.exit()
    rows=study.read('results.json')
    data=dict(system=[platform.platform(),platform.python_version(),np.__version__],timings=[bench(next(r for r in rows if r['case']==name and r['n']==n),o.many.Grid(d,b)) for name,d,b in trials.CASES for n in truth.SIZES])
    report(data)
    if '--save' in sys.argv:Path('times.json').write_text(json.dumps(data))
    else:
        for a,b in zip(data['timings'],study.read('times.json')['timings'],strict=True):assert a['inv']==b['inv']
