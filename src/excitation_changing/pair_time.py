"""Raw training rows to 1,024 density queries. No device execution or communication."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,platform,json,time
from pathlib import Path
import numpy as np
import excitation as ex,study,trials,truth,turns,overlap,model,fast_control,pair_gate,pair_test as ev,probe_test,response,pair_mps
KEYS=('selector','pilot','net','deph','prod','exchange','quad','dual','plain','tuned','mps8','probe_host','address_host')
def run(key,X,g,Q,cfg,tuned,counts,probe):
    if key=='selector':q=fast_control.fit(g,X)
    else:
        src=turns.source(g,X);p=src[2]
        if key=='pilot':q=p
        elif key=='quad':
            C=overlap.Cuts(p,overlap.split(g.d,g.bits));q=overlap.positive(p+.08**2*overlap.diag_phase2(C))
        elif key=='dual':q=turns.Features(g,src).build(1.).shrink(.35,.10)
        else:
            f,_,_=ex.from_source(g,src)
            if key in ('net','exchange'):q=f.law(cfg[key])
            elif key=='deph':q=f.law(cfg[key],'dephased')
            elif key=='prod':q=f.law(cfg[key],'product')
            elif key=='plain':q=f.law(cfg[key],'classical')
            elif key=='tuned':q=ex.decode(f.basis,response.second(f.alpha,*ex.schedule(f.alpha,tuned)))
            elif key=='mps8':q=ex.decode(f.basis,pair_mps.solve(f.alpha,ex.edges(f.alpha,cfg['net']),8)[0])
            else:
                # Cached circuit. Two Rxz settings or the full address isometry.
                a,b=ex.schedule(f.alpha,cfg['net'])
                params=np.r_[2*f.alpha,np.tile([a+b,a-b],len(ex.pairs(len(f.alpha))))]
                if key=='address_host':
                    pars=pair_gate.bind(f.basis)
                    q=counts/counts.sum()
                elif key=='probe_host':
                    v=2*probe/32768-1
                    q=ex.decode(f.basis,v/max(1.,np.linalg.norm(v)))
                else:raise KeyError(key)
    return model.query(g,q,Q),q
def bench(r,g,tuned,expected):
    cfg=ev.policy()
    X,W=trials.sample(r['case'],g,r['n'],r['seed'])
    f=ex.fit(X,g.bits);N=len(f.alpha);E=len(ex.pairs(N))
    rng=np.random.default_rng(r['seed']+91517);Q=rng.random((1024,g.d))
    z=ex.exact(f.alpha,*ex.schedule(f.alpha,cfg['net']))[0][0]
    counts=rng.multinomial(g.M*4096,ex.decode(f.basis,z))
    probe=rng.binomial(32768,np.clip((1+z)/2,0.,1.))
    ms={k:[] for k in KEYS}
    for j in range(8):
        for k in rng.permutation(KEYS):
            start=time.perf_counter_ns()
            v,q=run(k,X,g,Q,cfg,tuned,counts,probe)
            dt=(time.perf_counter_ns()-start)*1.e-6
            if j:ms[k].append(dt)
            else:
                assert np.isfinite(v).all() and len(v)==1024
                if not k.endswith('host'):
                    H=np.sqrt(max(0.,1-np.sqrt(q)@W.mean(0)))
                    assert abs(H-(expected if k=='tuned' else r['res'][k]))<2e-9
    return dict(case=r['case'],n=r['n'],seed=r['seed'],ms=ms,N=N,edges=E,full=pair_gate.counts(g.m,N,E),probe=pair_gate.counts(1,N,E))
def report(t):
    print(t['machine'],t['kernel'])
    for stress in (False,True):
        w=[r for r in t['rows'] if r['case'].startswith('sign')==stress]
        pairs=sorted({(r['case'],r['n']) for r in w})
        print('STRESS' if stress else 'ORDINARY',len(w),'median ms')
        for k in KEYS:
            z=[np.median([r['ms'][k] for r in w if (r['case'],r['n'])==p]) for p in pairs]
            print(k,'%.5f'%np.median(z))
        print('N, E, full width, full CX, probe CX',sorted(set((r['N'],r['edges'],r['full']['width'],r['full']['cx'],r['probe']['cx']) for r in w)))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('pair_time.json'));sys.exit()
    data=study.read('pair_results.json')
    ps=study.read('probe_results.json');lookup={r['seed']:r['res']['tuned'] for r in ps['rows']}
    rows=[bench(r,ex.Grid(d,b),ps['policy'],lookup[r['seed']]) for name,d,b in trials.CASES for n in truth.SIZES for r in [z for z in data if z['case']==name and z['n']==n][:2]]
    out=dict(machine=[platform.platform(),platform.python_version(),np.__version__],kernel='C++' if ex.kernel() else 'numpy',rows=rows)
    report(out)
    if '--save' in sys.argv:Path('pair_time.json').write_text(json.dumps(out))
