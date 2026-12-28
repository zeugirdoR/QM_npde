"""Endpoints start with observation arrays and return 1024 continuous density evaluations."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import json,time,platform,sys
from collections import Counter
from pathlib import Path
import numpy as np, study as sc,truth,estimator as est,pulse_gate,turns as t,model,echo
from roots import Grid
NAMES=['gradient','echo','shrink','dephased','exact','amplitudes','instant','qhost','dhost']
def one(g,row,W):
    seed=row['seed'];X=truth.data(row['case'],g,row['n'],seed)
    rng=np.random.default_rng(seed+7121);Q=rng.random((1024,g.d));L=16384*g.M
    F=est.learn(X,g.bits)
    yes=rng.multinomial(L,F.law());no=rng.multinomial(L,F.law('dephased'))
    inv={};times={k:[] for k in NAMES}
    for rep in range(8):
        for k in rng.permutation(NAMES):
            start=time.perf_counter_ns()
            if k=='gradient':y=t.source(g,X)[2]
            elif k=='echo':
                p,h=echo.protected_fit(g,X);y=echo.mix(p,h)
            else:
                C=est.setup(g,X).build(1.)
                if k=='shrink':y=C.shrink(.30,.2)
                elif k=='dephased':y=est.dephased(C)
                elif k=='exact':y=est.classical(C)
                else:
                    if k=='dhost':
                        spec=[('P',.75),('Q',.5)];tilt=0.;dep=(1,)
                    else:
                        f=est.fit(C);spec,tilt,dep=f.spec('coherent')
                    if k=='amplitudes':y=f.law()
                    else:
                        if k!='instant':ops=pulse_gate.ops(g,C.p,C.wp,C.fq,spec,tilt,dep)
                        counts=no if k=='dhost' else yes
                        if counts.shape!=(g.M,) or counts.min()<0 or counts.sum()!=L:raise ValueError
                        y=counts/L
            answer=model.query(g,y,Q)
            elapsed=(time.perf_counter_ns()-start)/1.e6
            if rep:times[k].append(elapsed)
            assert len(answer)==1024 and np.min(answer)>=0
            if k in ('qhost','dhost'):
                count=dict(Counter(o[0] for o in ops));del ops
                assert count==inv.setdefault(str(k),count)
            elif k!='instant':
                name='coherent' if k in ('amplitudes','exact') else k
                assert abs(truth.assess(y,W)['H']-row['res'][name])<1.e-9
    print(row['case'],row['n'],'D',g.M,'gates',sum(inv['qhost'].values()),sum(inv['dhost'].values()),'ms',np.round([np.median(times[k]) for k in NAMES],3),flush=True)
    return dict(case=row['case'],n=row['n'],seed=seed,D=g.M,shots=L,times=times,inventory=inv)
def report(rows):
    x=np.array([[np.median(r['times'][k]) for k in NAMES] for r in rows])
    print(NAMES);print('medians ms',np.median(x,0));print('Faster than exact',np.sum(x<x[:,4,None],axis=0))
    for k in ('qhost','dhost'):
        g=np.array([sum(r['inventory'][k].values()) for r in rows])
        print(k,'gates min median max',min(g),np.median(g),max(g),'median total',np.median(g*np.array([r['shots'] for r in rows])))
if __name__=='__main__':
    if '--read' in sys.argv:report(sc.read('timing.json'));sys.exit()
    print(platform.platform(),platform.python_version(),NAMES)
    out=[];rows=sc.read('results.json')
    for i,(name,d,bits) in enumerate(truth.CASES):
        g=Grid(d,bits);W=truth.continuous_weights(name,g)
        for r in rows[96*i:96*i+96:48]:out.append(one(g,r,W))
    report(out)
    if '--save' in sys.argv:Path('timing.json').write_text(json.dumps(out,separators=(',',':')))
    else:
        for a,b in zip(out,sc.read('timing.json')):assert a['inventory']==b['inventory']
