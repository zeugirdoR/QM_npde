"""Time observation arrays through 1,024 density queries. Instant device responses."""
from pathlib import Path
import os,sys,json,time,platform
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np,study as sc, triad as tr,model as m,truth,sectors as st,live
from roots import Grid
NAMES=('pilot','blend','prior_tangent','prior_frozen','linear','three','free','host')
def one(g,row,W):
    seed=row['seed'];X=truth.data(row['case'],g,row['n'],seed)
    rng=np.random.default_rng(seed+67563);queries=rng.random((1024,g.d))
    L=g.M*32768;q=tr.fit(g,X);counts=rng.multinomial(L,q)
    record=[]
    def reply(pg,shots):
        assert shots==L
        if pg is not None:record.append((pg.wires,pg.count(),pg.inventory()))
        return counts
    def run(method):
        start=time.perf_counter_ns()
        if method=='pilot':p=st.classical(g,X)
        elif method=='blend':p=st.classical(g,X,'blend')
        elif method=='three':p=tr.fit(g,X)
        elif method=='linear':p=tr.learn(g,X).gradient()
        elif method=='prior_tangent':
            s,b,_,_=st.pilots(g,X);p=sc.tangent(g,s,live.norm(b))
        elif method=='prior_frozen':p=live.fit(g,X,eta=.1875,frozen=True)
        elif method=='host':p=tr.fit(g,X,backend=reply)
        elif method=='free':
            C=tr.learn(g,X);pulses=C.pulses()
            out=np.asarray(reply(None,L))
            if out.shape!=(g.M,) or out.dtype.kind not in 'iu' or out.min()<0 or out.sum()!=L:raise ValueError
            p=out/L
        d=m.query(g,p,queries)
        elapsed=(time.perf_counter_ns()-start)/1.e6
        assert len(d)==1024 and min(d)>=0
        if method in ('free','host'):assert np.array_equal(p,counts/L)
        else:assert abs(truth.assess(p,W)['H']-row['res'][method])<1.e-9
        return elapsed
    times={k:[] for k in NAMES}
    for k in range(6):
        for name in rng.permutation(NAMES):
            dt=run(name)
            if k:times[name].append(dt)
    assert all(a==record[0] for a in record)
    wires,gates,inv=record[0]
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
        for r in sc.read('test_sample.json')[::48]:
            if r['case']==case:rows.append(one(g,r,W))
    report(rows)
    if '--save' in sys.argv:path.write_text(json.dumps(rows,separators=(',',':')))
    else:
        for a,b in zip(rows,sc.read(path)):
            assert all(a[k]==b[k] for k in ['seed','shots','wires','gates','inventory','total'])
