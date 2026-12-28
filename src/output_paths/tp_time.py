"""Wall time of CPU estimators and a host-only projection of a quantum run."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import sys,json,time,platform
import numpy as np
import turns,overlap,trials,truth,model,study,fast_control, signed as s,s_test,twopop as tp,tp_gates,tp_test as ev
KEYS=['fast','full','dual','quad','net','matched','deph','root','old_root','pair','zero','host']
@lru_cache(None)
def library():
    f=ct.CDLL(str(Path(__file__).resolve().with_name('libtp.so'))).exchange
    f.argtypes=[ct.c_int]*3+[ct.c_void_p]*4+[ct.c_int,ct.c_void_p];f.restype=None
    return f
def simulate(v,p,pin):
    x,k,ridge,t,gamma,L=p
    assert gamma==0
    a=tp.axis(v,x)
    r,b,U,angle=[np.ascontiguousarray(z,np.float64) for z in (a.r,tp.target(v,k),a.U,t*a.weights(ridge)/L)]
    q=np.empty_like(r)
    library()(len(r),len(U),int(L),r.ctypes.data,b.ctypes.data,U.ctypes.data,angle.ctypes.data,int(pin),q.ctypes.data)
    return tp.normalize(q)
def run(k,g,X,Q,cfg,strings):
    if k=='fast':q=fast_control.fit(g,X)
    elif k in ('full','quad','dual'):
        src=turns.source(g,X)
        if k=='full':q=src[2]
        elif k=='dual':q=turns.Features(g,src).build(1.).shrink(.35,.10)
        elif k=='quad':
            C=overlap.Cuts(src[2],overlap.split(g.d,g.bits))
            q=overlap.positive(src[2]+.08**2*overlap.diag_phase2(C))
    else:
        parts=[]
        for v,bits in zip(s.split(g,X),strings):
            if k in ('net','matched','deph'):r=simulate(v,cfg['deph' if k=='deph' else 'net'],k!='net')
            elif k=='zero':r=s.geometry(v.f,cfg['net'][0])[0]
            elif k=='root':r=tp.predict(v,cfg['root'],'root')
            elif k=='old_root':r=v.law(s_test.policy()['root'],'class')
            elif k=='pair':r=tp.predict(v,cfg['pair'])
            elif k=='host':
                # Circuit specification and histogram of pre-recorded A strings only.
                inputs=tp.program(v,cfg['net'])
                r=np.bincount(bits,minlength=g.M)/len(bits)
            else:raise ValueError(k)
            parts.append(r)
        q=(parts[0]+parts[1])*.5
    return model.query(g,q,Q),q
def bench(row):
    g,X,W,folds=s.data(row);cfg=ev.policy()
    rng=np.random.default_rng(row['seed']+95007);Q=rng.random((1024,g.d))
    strings=[];inv=[]
    for v in folds:
        law=tp.predict(v,cfg['net'])
        strings.append(rng.choice(len(law),size=512,p=law))
        inv.append(tp_gates.counts(len(law),len(tp.program(v,cfg['net'])[2])))
        for kind in ('net','deph'):
            np.testing.assert_allclose(simulate(v,cfg[kind],kind=='deph'),tp.predict(v,cfg[kind],kind),atol=1.e-11,rtol=0.)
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
        print('median CX',np.median([u['cx'] for r in w for u in r['inv']]))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('tp_time.json'));sys.exit()
    data=study.read('tp_results.json')
    rows=[bench(row) for name,d,b in trials.CASES for n in truth.SIZES for row in [r for r in data if r['case']==name and r['n']==n][:2]]
    out=dict(machine=[platform.platform(),platform.python_version(),np.__version__],rows=rows)
    report(out)
    if '--save' in sys.argv:Path('tp_time.json').write_text(json.dumps(out))
