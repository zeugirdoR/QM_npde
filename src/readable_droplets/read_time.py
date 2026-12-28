"""Wall time for training data to query results. Host row omits actual QPU time."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,json,time,platform
from pathlib import Path
import numpy as np
import turns,overlap,trials,truth,model,study,fast_control,readable as rd,read_test as ev,read_gate,pairwise,all_mps
KEYS=['selector','pilot','dual','quad','net','deph','single','prod','shrink','pairwise','mps8','host']
def reduce_shots(f,strings):
    # One row per measured bit string. No use of a histogram with 2^N entries.
    v=1.-2.*strings
    return f.decode(rd.join(v.mean(0),(v.T@v)/len(v)))
def run(k,g,X,Q,cfg,strings,extra):
    if k=='selector':q=fast_control.fit(g,X)
    else:
        src=turns.source(g,X)
        if k=='pilot':q=src[2]
        elif k=='dual':q=turns.Features(g,src).build(1.).shrink(.35,.10)
        elif k=='quad':
            C=overlap.Cuts(src[2],overlap.split(g.d,g.bits))
            q=overlap.positive(src[2]+.08**2*overlap.diag_phase2(C))
        else:
            f=rd.encode(g,src)
            if k=='net':q=f.law(cfg[k])
            elif k in ('deph','prod'):q=f.law(cfg[k],k)
            elif k=='single':q=f.independent(rd.dense(*f.setting(cfg[k]))[0][0,:f.n])
            elif k=='shrink':q=ev.shrink(f,cfg[k])
            elif k=='pairwise':
                d=pairwise.drives(f,src[3])
                m=pairwise.coherent(f,*pairwise.pulse(f,d,cfg['net'],[extra['net']]))
                q=f.decode(m[0])
            elif k=='mps8':
                x,c,_=all_mps.solve(*f.circuit(cfg['net']),8)
                q=f.decode(rd.join(x,c))
            elif k=='host':
                alpha,a,b=f.setting(cfg['net'])
                pars=np.r_[2*alpha,np.tile([a+b,a-b],f.n*(f.n-1)//2)]
                q=reduce_shots(f,strings)
            else:raise ValueError(k)
    return model.query(g,q,Q),q
def bench(row,g,extra,target):
    X,W=trials.sample(row['case'],g,row['n'],row['seed']);cfg=ev.policy()
    f=rd.fit(X,g.bits);rng=np.random.default_rng(row['seed']+95007);Q=rng.random((1024,g.d))
    m,p=rd.dense(*f.setting(cfg['net']))
    s=rng.choice(len(p),size=1024,p=p/p.sum())
    strings=((s[:,None]>>np.arange(f.n))&1).astype(np.uint8)
    assert max(abs(f.measure(np.bincount(s,minlength=len(p)))-reduce_shots(f,strings)))<1.e-12
    ms={k:[] for k in KEYS}
    for j in range(8):
        for k in rng.permutation(KEYS):
            tic=time.perf_counter_ns();v,q=run(k,g,X,Q,cfg,strings,extra)
            dt=(time.perf_counter_ns()-tic)*1e-6
            if j:ms[k].append(dt)
            else:
                assert np.isfinite(v).all() and len(v)==1024
                if k!='host':
                    h=np.sqrt(max(0.,1.-np.sqrt(q)@W.mean(0)))
                    assert abs(h-(target if k=='pairwise' else row['res'][k]))<2.e-9
    return dict(case=row['case'],seed=row['seed'],n=row['n'],ms=ms,inv=read_gate.counts(f.n,len(rd.ex.pairs(f.n))))
def report(out):
    print(out['machine'])
    for stress in [False,True]:
        w=[r for r in out['rows'] if r['case'].startswith('sign')==stress]
        g=sorted(set((r['case'],r['n']) for r in w))
        print('STRESS' if stress else 'ORDINARY',len(w),'median ms')
        for k in KEYS:
            vals=[np.median([r['ms'][k] for r in w if (r['case'],r['n'])==t]) for t in g]
            print(k,round(np.median(vals),5))
        print('width, CX, Ry',sorted(set((r['inv']['width'],r['inv']['cx'],r['inv']['ry']) for r in w)))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('read_time.json'));sys.exit()
    data=study.read('read_results.json');opt=study.read('pairwise.json')
    target={r['seed']:r['res']['net'] for r in opt['rows']}
    rows=[bench(row,rd.Grid(d,b),opt['extra'],target[row['seed']]) for name,d,b in trials.CASES for n in truth.SIZES for row in [r for r in data if r['case']==name and r['n']==n][:2]]
    out=dict(machine=[platform.platform(),platform.python_version(),np.__version__,'compiled' if rd.kernel() else 'numpy'],rows=rows)
    report(out)
    if '--save' in sys.argv:Path('read_time.json').write_text(json.dumps(out))
