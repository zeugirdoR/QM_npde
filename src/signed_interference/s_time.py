"""Repeatable CPU protocol. Readout-only host branch omits device runtime entirely."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,json,time,platform
from pathlib import Path
import numpy as np
import turns,overlap,trials,truth,model,study,fast_control, pairamp as pa,signed as s,s_test as ev,s_gates,s_wide
KEYS=['fast','full','dual','quad','previous','net','matched','deph','root','root_match','tangent','null','mps8','host']
def host(f,strings):
    i,j=pa.pairs(f.n);x=1.-2.*strings
    t=np.column_stack((np.ones(len(x)),x,x[:,i]*x[:,j]))
    return f.decode(t.T@t/len(t))
def run(k,g,X,Q,cfg,strings):
    if k=='fast':q=fast_control.fit(g,X)
    elif k in ('full','quad','dual','previous'):
        src=turns.source(g,X)
        if k=='full':q=src[2]
        elif k=='dual':q=turns.Features(g,src).build(1.).shrink(.35,.10)
        elif k=='quad':
            C=overlap.Cuts(src[2],overlap.split(g.d,g.bits))
            q=overlap.positive(src[2]+.08**2*overlap.diag_phase2(C))
        elif k=='previous':q=pa.encode(g,src).law(ev.prior())
    else:
        parts=[]
        for v,bits in zip(s.split(g,X),strings):
            f=v.f
            if k=='net':r=v.law(cfg['net'])
            elif k=='null':r=f.independent(np.full(f.n,cfg['net'][0]))
            elif k in ('matched','deph'):
                p=cfg['net' if k=='matched' else 'deph'];a=v.params(p)[2]
                r=f.decode(s_wide.dephgram(f.n,a,p[0]))
            elif k in ('root','root_match'):r=v.law(cfg['net' if k=='root_match' else 'root'],'class')
            elif k=='tangent':r=v.law(cfg['tangent'],'tangent')
            elif k=='mps8':
                p=cfg['net'];a=v.params(p)[2]
                r=f.decode(s.mps(f.n,a,p[0],8)[0])
            elif k=='host':
                p=cfg['net'];a=v.params(p)[2]
                pars=np.r_[2*a[pa.order(f.n)],np.full(f.n,np.arcsin(p[0])-np.pi/2)]
                r=host(f,bits)
            else:raise ValueError(k)
            parts.append(r)
        q=(parts[0]+parts[1])*.5
    return model.query(g,q,Q),q
def bench(row):
    g,X,W,folds=s.data(row);cfg=ev.policy()
    rng=np.random.default_rng(row['seed']+95007);Q=rng.random((1024,g.d))
    strings=[]
    for v in folds:
        f=v.f;p=cfg['net'];a=v.params(p)[2]
        law=s.dense(f.n,a,p[0])[0]
        bits=rng.choice(len(law),size=512,p=law)
        mat=((bits[:,None]>>np.arange(f.n))&1).astype(np.uint8)
        assert max(abs(f.from_prob(np.bincount(bits,minlength=len(law))/512)-host(f,mat)))<1.e-12
        strings.append(mat)
    ms={k:[] for k in KEYS}
    for j in range(6):
        for k in rng.permutation(KEYS):
            tic=time.perf_counter_ns();val,q=run(k,g,X,Q,cfg,strings)
            dt=(time.perf_counter_ns()-tic)*1e-6
            if j:ms[k].append(dt)
            else:
                assert np.isfinite(val).all() and len(val)==1024
                if k!='host':
                    h=np.sqrt(max(0.,1.-np.sqrt(q)@W.mean(0)))
                    assert abs(h-row['res'][k])<2.e-9,(k,h,row['res'][k])
    return dict(case=row['case'],seed=row['seed'],n=row['n'],ms=ms,inv=s_gates.counts(f.n,len(pa.rd.ex.pairs(f.n))))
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
    if '--read' in sys.argv:report(study.read('s_time.json'));sys.exit()
    data=study.read('s_results.json')
    rows=[bench(row) for name,d,b in trials.CASES for n in truth.SIZES for row in [r for r in data if r['case']==name and r['n']==n][:2]]
    out=dict(machine=[platform.platform(),platform.python_version(),np.__version__],rows=rows)
    report(out)
    if '--save' in sys.argv:Path('s_time.json').write_text(json.dumps(out))
