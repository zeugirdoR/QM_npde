"""CPU benchmark, including the matched no-growth and dephased comparisons."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,json,platform,time,ctypes as ct
from pathlib import Path
from functools import lru_cache
import numpy as np
import recombine as rc
import tp_time as prev,rc_test as ev,dynamic as dy,rc_gates as gt,signed as sg,twopop as tp,model,trials,truth,study
KEYS=['net','matched_deph','deph','scalar','previous_dynamic','old_damp','root','host','fast','dual','quad']
@lru_cache(None)
def lib():
    f=ct.CDLL(str(Path(__file__).resolve().with_name('libdy.so'))).launch
    f.argtypes=[ct.c_int]*3+[ct.c_void_p]*6;f.restype=None
    return f
def pred(unit,k,cfg):
    p=cfg[k if k in ('deph','scalar') else 'net']
    t,*angles=p
    ax=tp.axis(unit,.93);r=ax.r;b=tp.target(unit,0)
    if k=='root':return tp.classical(ax,b,.01,.5)
    U=np.ascontiguousarray(ax.U);angles0=t*ax.weights(.01)/4
    v=np.empty_like(r);s=np.empty_like(r)
    lib()(len(r),len(U),4,*[x.ctypes.data for x in (r,b,U,angles0,v,s)])
    ref=(v@v)*r*r
    if k=='old_damp':return tp.normalize(ref+s*s+2*(v@r)*np.cos(.55)**3*r*s)
    F=dy.Frame(r);a,w=dy.fields(F,v,s)
    if k=='previous_dynamic':
        xi=dy.paths(F.m,.35,1.2,F.m)
        Q,M=dy.moments(F,w,a,xi)
        return tp.normalize(ref+Q[0]+2*r*M[0])
    mode=1 if k=='net' else (8 if k=='scalar' else 2)
    Q,Qd,G,c,z=rc.contract(F,a,w,angles,mode)
    if k=='net':return tp.normalize(ref+Q[0]+2*r*F.apply(w*G[0],True))
    if k=='scalar':return tp.normalize(ref+s*s+2*c[0,0]*r*s)
    return tp.normalize(ref+Qd[0]+2*c[0,0]*r*s)
def run(k,g,X,Q,cfg,strings):
    if k in ('fast','dual','quad'):return prev.run(k,g,X,Q,cfg,None)
    parts=[]
    for v,bits in zip(sg.split(g,X),strings):
        if k=='host':
            inputs=rc.program(v,cfg['net'])
            r=np.bincount(bits,minlength=g.M)/len(bits)
        else:r=pred(v,k,cfg)
        parts.append(r)
    q=np.mean(parts,0)
    return model.query(g,q,Q),q
def bench(row):
    g,X,W,folds=sg.data(row);cfg=ev.policy()
    rng=np.random.default_rng(row['seed']+95007);Q=rng.random((1024,g.d))
    strings=[];inv=[]
    for v in folds:
        law=rc.predict(v,cfg['net']);np.testing.assert_allclose(law,pred(v,'net',cfg),rtol=0,atol=1.e-11)
        strings.append(rng.choice(len(law),size=512,p=law))
        inv.append(gt.counts(len(law),len(rc.program(v,cfg['net'])[2])))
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
    return dict(case=row['case'],seed=row['seed'],n=row['n'],ms=ms,inv=inv)
def report(out):
    print(out['machine'])
    for stress in [False,True]:
        w=[r for r in out['rows'] if r['case'].startswith('sign')==stress]
        g=sorted(set((r['case'],r['n']) for r in w))
        print('STRESS' if stress else 'ORDINARY',len(w),'median ms across stratum medians, median paired time relative to the coherent simulator')
        for k in KEYS:
            vals=[np.median([r['ms'][k] for r in w if (r['case'],r['n'])==t]) for t in g]
            ratios=[np.median(r['ms'][k])/np.median(r['ms']['net']) for r in w]
            print(k,round(np.median(vals),5),round(np.median(ratios),4))
        print('median CX subset',np.median([u['cx'] for r in w for u in r['inv']]))
        sizes={name:1<<(d*b) for name,d,b in trials.CASES}
        c=[gt.counts(sizes[r['case']],u['E']*4)['cx'] for r in study.read('rc_results.json') if r['case'].startswith('sign')==stress for u in r['info']]
        print('median CX all',np.median(c),'max',max(c))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('rc_time.json'));sys.exit()
    data=study.read('rc_results.json')
    rows=[bench(row) for name,d,b in trials.CASES for n in truth.SIZES for row in [r for r in data if r['case']==name and r['n']==n][:2]]
    out=dict(machine=[platform.platform(),platform.python_version(),np.__version__],rows=rows)
    report(out)
    if '--save' in sys.argv:Path('rc_time.json').write_text(json.dumps(out))
