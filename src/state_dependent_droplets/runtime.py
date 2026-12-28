"""Time from observations to 1,024 queries including known-input processing."""
from pathlib import Path
import os,sys,json,time,platform
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np,live as l, live_gates as gates,readout,model as m,truth,bench as e,sectors as st
from roots import Grid
from replication import tangent
TUNED='--tuned' in sys.argv
RATIO=32768
ETA=.25 if TUNED else .125
PREVIOUS=.1875 if TUNED else .125
METHODS=('root','blend','frozen','live','compressed','free','host')+(('tangent',) if TUNED else ())
def trial(g,row,W):
    name,n,seed=row['case'],row['n'],row['seed']
    X=e.data(g,name,n,seed)
    rng=np.random.default_rng(seed+449813)
    queries=rng.random((1024,g.d));L=g.M*RATIO
    q=l.fit(g,X,eta=ETA);hist=rng.multinomial(L,q)
    seen=[];errors=[]
    def reply(program,shots):
        assert shots==L
        if program is not None:seen.append(program)
        return hist
    def measure(method):
        t=time.perf_counter_ns()
        if method in ('root','blend'):p=st.classical(g,X,kind=method)
        elif method in ('live','frozen'):p=l.fit(g,X,eta=PREVIOUS if method=='frozen' else ETA,frozen=(method=='frozen'))
        elif method=='compressed':
            s,b,_,_=st.pilots(g,X);v=l.norm(b)
            y=l.vector(g,s,v,eta=ETA)
            A,B,err=readout.compress(*l.factors(g,s,v,y),tol=1.e-6)
            p=l.fold(g,A,B)
        elif method=='tangent':
            s,b,_,_=st.pilots(g,X);p=tangent(g,s,l.norm(b))
        elif method=='host':p=l.fit(g,X,eta=ETA,backend=reply)
        elif method=='free':
            s,b,_,_=st.pilots(g,X);b=l.norm(b)
            counts=np.asarray(reply(None,L))
            if counts.shape!=(g.M,) or counts.dtype.kind not in 'iu' or counts.min()<0 or counts.sum()!=L:raise ValueError
            p=counts/L
        y=m.query(g,p,queries)
        dt=(time.perf_counter_ns()-t)/1.e6
        if method=='compressed':
            h=np.linalg.norm(np.sqrt(q)-np.sqrt(p))/np.sqrt(2)
            assert h<=err+5.e-10
            errors.append([len(A),err,h])
        elif method in ('host','free'):assert np.array_equal(p,hist/L)
        elif method=='root' and TUNED:pass
        else:assert abs(truth.assess(p,W)['H']-row['res'][method])<1.e-9
        assert len(y)==1024 and np.all(y>=0)
        return dt
    log={k:[] for k in METHODS}
    for i in range(6):
        for k in rng.permutation(METHODS):
            dt=measure(k)
            if i:log[k].append(dt)
    assert len(seen)==6 and len(set(x.count() for x in seen))==1
    pg=seen[0];ops=pg.count()
    print(name,n,g.M,'rank',errors[0][0],'wires',pg.wires,'gates',ops,'ms',np.round([np.median(log[k]) for k in METHODS],3),flush=True)
    return dict(case=name,n=n,seed=seed,D=g.M,shots=L,wires=pg.wires,gates=ops,
                inventory=pg.inventory(),total=ops*L,compact=errors[0],times=log)
def summary(rows):
    t=np.array([[np.median(r['times'][k]) for k in METHODS] for r in rows])
    print('Meanings',METHODS)
    print('Medians in ms',np.median(t,axis=0))
    print('Faster than blend',np.sum(t<t[:,1,None],axis=0))
    print('Rank and error (bound then actual), median and maximum',np.median([r['compact'] for r in rows],0),np.max([r['compact'] for r in rows],0))
    for k in ['wires','shots','gates','total']:
        x=[r[k] for r in rows]
        print(k,'min median max',min(x),np.median(x),max(x))
if __name__=='__main__':
    path=Path('tuned_runtime.json' if TUNED else 'runtime.json')
    if '--read' in sys.argv:summary(e.read(path));sys.exit()
    print(platform.platform(),platform.python_version(),'eta, fixed eta',ETA,PREVIOUS)
    print('Single-threaded libraries. 1 warmup and 5 repetitions, random order. Instant histogram. Host builds reusable gate blocks.')
    rows=[]
    for name,d,b in truth.CASES:
        g=Grid(d,b);W=truth.continuous_weights(name,g)
        for row in (e.read('replication.json')[::48] if TUNED else e.read('new.json')[:288:24]):
            if row['case']==name:rows.append(trial(g,row,W))
    summary(rows)
    if '--save' in sys.argv:path.write_text(json.dumps(rows,separators=(',',':')))
    else:
        orig=e.read(path)
        assert len(orig)==len(rows)
        for x,y in zip(orig,rows):
            assert all(x[k]==y[k] for k in ['case','n','seed','shots','gates','wires','inventory','total'])
