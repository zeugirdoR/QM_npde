"""Paired warm timings. Simulated headlines exclude physical runtime."""
from pathlib import Path
from collections import Counter
import os,sys,json,time,platform
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np,study as sc, model,truth,sectors as st,correlation as co,cor_gate,live
from roots import Grid
NAMES=('pilot','blend','prior_tangent','prior_frozen','pure','factor','reuse','free','host')
def one(g,row,W):
    seed=row['seed'];X=truth.data(row['case'],g,row['n'],seed)
    rng=np.random.default_rng(seed+67563);queries=rng.random((1024,g.d))
    L=g.M*32768;q=co.fit(g,X,1.);counts=rng.multinomial(L,q)
    record=[]
    def run(method):
        start=time.perf_counter_ns()
        if method=='pilot':p=model.pilot(g,X)[1]
        else:
            s,b,*_=st.pilots(g,X)
            if method=='blend':p=st.norm2(.75*s+.25*b)
            elif method=='prior_tangent':p=sc.tangent(g,s,b/np.linalg.norm(b))
            elif method=='prior_frozen':p=live.law(g,s,b/np.linalg.norm(b),eta=.1875,frozen=True)
            else:
                P=co.Plan(s,b)
                if method=='pure':p=P.pure(.5)
                elif method=='factor':p=co.factor(P,1.)
                elif method=='reuse':p=P.law(1.)
                elif method in ('free','host'):
                    specs=P.specs(1.)
                    if method=='host':cmd=cor_gate.ops(P.c,P.l,P.p,specs)
                    if counts.shape!=(g.M,) or counts.dtype.kind not in 'iu' or counts.min()<0 or counts.sum()!=L:raise ValueError
                    p=counts/L
        d=model.query(g,p,queries)
        elapsed=(time.perf_counter_ns()-start)/1.e6
        assert len(d)==1024 and min(d)>=0
        if method=='host':record.append(dict(Counter(o[0] for o in cmd)))
        if method not in ('host','free'):assert abs(truth.assess(p,W)['H']-row['res'][method])<1.e-9
        return elapsed
    times={k:[] for k in NAMES}
    for k in range(6):
        for name in rng.permutation(NAMES):
            dt=run(name)
            if k:times[name].append(dt)
    assert all(a==record[0] for a in record)
    wires=3*g.m;inv=record[0];gates=sum(inv.values())
    print(row['case'],row['n'],'D',g.M,'wires',wires,'gates',gates,'median ms',np.round([np.median(times[k]) for k in NAMES],3),flush=True)
    return dict(case=row['case'],n=row['n'],seed=seed,D=g.M,shots=L,wires=wires,gates=gates,inventory=inv,total=gates*L,times=times)
def report(rows):
    x=np.array([[np.median(r['times'][k]) for k in NAMES] for r in rows])
    print(NAMES);print('Medians',np.median(x,0));print('faster than prior gradient',np.sum(x<x[:,2,None],0))
    for key in ['wires','gates','shots','total']:
        v=[r[key] for r in rows];print(key,'min median max',min(v),np.median(v),max(v))
if __name__=='__main__':
    path=Path('timing.json')
    if '--read' in sys.argv:report(sc.read(path));sys.exit()
    print(platform.platform(),platform.python_version())
    print('Warmup and five timed trials, random order. Single thread per numerical library. Instant histogram in both host paths.')
    rows=[]
    for case,d,k in truth.CASES:
        g=Grid(d,k);W=truth.continuous_weights(case,g)
        for r in sc.read('holdout.json')[::48]:
            if r['case']==case:rows.append(one(g,r,W))
    report(rows)
    if '--save' in sys.argv:path.write_text(json.dumps(rows,separators=(',',':')))
    else:
        for a,b in zip(rows,sc.read(path)):
            assert all(a[k]==b[k] for k in ['seed','shots','wires','gates','inventory','total'])
