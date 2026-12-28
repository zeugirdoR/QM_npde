"""Single worker from raw in-memory training matrix to 1,024 density queries."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,json,time,platform
from pathlib import Path
import numpy as np
import turns,overlap,trials,truth,model,study,fast_control, pairamp as pa, amp_test as ev, amp_tune as tune, read_gate, all_mps,fourmps
KEYS=['fast','pilot','dual','quad','previous','net','matched','deph','prod','direct','square','mps8','mps16','diag8','host']
def host(f,strings):
    i,j=pa.pairs(f.n)
    x=1.-2.*strings
    t=np.column_stack((np.ones(len(x)),x,x[:,i]*x[:,j]))
    return f.decode(t.T@t/len(t))
def fit_query(k,g,X,Q,cfg,strings):
    if k=='fast':q=fast_control.fit(g,X)
    else:
        src=turns.source(g,X)
        if k=='pilot':q=src[2]
        elif k=='dual':q=turns.Features(g,src).build(1.).shrink(.35,.10)
        elif k=='quad':
            C=overlap.Cuts(src[2],overlap.split(g.d,g.bits))
            q=overlap.positive(src[2]+.08**2*overlap.diag_phase2(C))
        elif k=='previous':q=pa.rd.encode(g,src).law(ev.previous())
        else:
            f=pa.encode(g,src)
            if k=='net':q=f.law(cfg[k])
            elif k in ('deph','prod'):q=f.law(cfg[k],k)
            elif k=='matched':q=f.law(cfg['net'],'deph')
            elif k in ('square','direct'):q=tune.classical(f,cfg['square' if k=='square' else 'class'],k=='square')
            elif k in ('mps8','mps16'):
                G,_=fourmps.solve(*f.circuit(cfg['net']),int(k[3:]))
                q=f.decode(G)
            elif k=='diag8':
                x,C,_=all_mps.solve(*f.circuit(cfg['net']),8)
                q=f.diag(pa.rd.join(x,C))
            elif k=='host':
                c=cfg['net'];a,u,w=f.setting(c[0],c[1:])
                pars=np.r_[2*a,(u+w).ravel(),(u-w).ravel()]
                q=host(f,strings)
            else:raise ValueError(k)
    return model.query(g,q,Q),q
def bench(row,g):
    X,W=trials.sample(row['case'],g,row['n'],row['seed']);cfg=ev.policy()
    f=pa.fit(X,g.bits);rng=np.random.default_rng(row['seed']+95007);Q=rng.random((1024,g.d))
    c=cfg['net'];p=pa.full(*f.setting(c[0],c[1:]))[0]
    s=rng.choice(len(p),size=1024,p=p)
    strings=((s[:,None]>>np.arange(f.n))&1).astype(np.uint8)
    assert max(abs(f.from_prob(np.bincount(s,minlength=len(p))/len(s))-host(f,strings)))<1.e-12
    ms={k:[] for k in KEYS}
    for j in range(8):
        for k in rng.permutation(KEYS):
            tic=time.perf_counter_ns();v,q=fit_query(k,g,X,Q,cfg,strings)
            dt=(time.perf_counter_ns()-tic)*1e-6
            if j:ms[k].append(dt)
            else:
                assert np.isfinite(v).all() and len(v)==1024
                if k not in ('host','fast'):
                    h=np.sqrt(max(0.,1.-np.sqrt(q)@W.mean(0)))
                    assert abs(h-row['res'][k])<2.e-9,(h,k,row['res'][k])
    return dict(case=row['case'],seed=row['seed'],n=row['n'],ms=ms,inv=read_gate.counts(f.n,len(pa.rd.ex.pairs(f.n))))
def report(out):
    print(out['machine'])
    for stress in [False,True]:
        w=[r for r in out['rows'] if r['case'].startswith('sign')==stress]
        g=sorted(set((r['case'],r['n']) for r in w))
        print('STRESS' if stress else 'ORDINARY',len(w),'median ms, median paired time relative to the coherent simulator')
        for k in KEYS:
            vals=[np.median([r['ms'][k] for r in w if (r['case'],r['n'])==t]) for t in g]
            ratios=[np.median(r['ms'][k])/np.median(r['ms']['net']) for r in w]
            print(k,round(np.median(vals),5),round(np.median(ratios),4))
        print('width, CX, Ry',sorted(set((r['inv']['width'],r['inv']['cx'],r['inv']['ry']) for r in w)))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('amp_time.json'));sys.exit()
    data=study.read('amp_results.json')
    rows=[bench(row,pa.Grid(d,b)) for name,d,b in trials.CASES for n in truth.SIZES for row in [r for r in data if r['case']==name and r['n']==n][:2]]
    out=dict(machine=[platform.platform(),platform.python_version(),np.__version__,'compiled' if pa.kernel() else 'numpy'],rows=rows)
    report(out)
    if '--save' in sys.argv:Path('amp_time.json').write_text(json.dumps(out))
