"""One learned pulse, with a backend that aggregates every shot into its output cell."""
from pathlib import Path
import numpy as np,json,time,sys
from roots import Grid
import model as m,truth,pair_gates as pg
def fit(g,X,backend=None,step=.25,ratio=32768,control=False):
    p,q,h=m.pilot(g,X);P,_=m.planes(g,np.sqrt(p),h)
    s=np.sqrt(q);rot=m.rotation(P,step)
    if backend is None:return m.Engine(g,s).evaluate(rot,control)
    if control:raise ValueError('The direct real filter is classical')
    L=int(g.M*ratio)
    counts=np.asarray(backend(pg.compile(g,s,rot),L))
    if counts.shape!=(g.M,) or counts.dtype.kind not in 'iu' or counts.min()<0 or counts.sum()!=L:
        raise ValueError('The backend must count every shot in exactly one cell.')
    return counts/L
def run(g,r):
    name,N,seed=r['case'],r['n'],r['seed']
    rng=np.random.default_rng(seed+346578)
    X=truth.data(name,g,N,seed);Q=rng.random((1024,g.d));L=32768*g.M
    p=fit(g,X);counts=rng.multinomial(L,p)
    names=['root','direct_control','exact','host','free_compile']
    times={k:[] for k in names};jobs=[]
    def backend(code,shots):
        assert shots==L
        return counts
    def record(code,shots):
        jobs.append(pg.gatecounts(code));return backend(code,shots)
    for i in range(5):
        for k in rng.permutation(names):
            start=time.perf_counter_ns()
            if k=='root':y=m.pilot(g,X)[1]
            elif k=='exact':y=fit(g,X)
            elif k=='direct_control':y=fit(g,X,control=True)
            elif k=='free_compile':
                a,b,h=m.pilot(g,X);rot=m.rotation(m.planes(g,np.sqrt(a),h)[0],.25)
                s=np.sqrt(b);y=backend(None,L)/L
            else:y=fit(g,X,backend)
            values=m.query(g,y,Q);dt=(time.perf_counter_ns()-start)*1.e-6
            assert min(values)>=0 and len(values)==1024 and abs(y.sum()-1)<1.e-9
            if i:times[k].append(dt)
    assert np.array_equal(fit(g,X,record),counts/L)
    gates=sum(jobs[0]['counts'].values())
    print(name,N,'shots',L,'gates',gates,'ms',np.median(list(times.values()),axis=1).round(5),flush=True)
    return dict(case=name,n=N,seed=seed,shots=L,gates=gates,inventory=jobs[0],times=times)
def summary(rows):
    x=np.array([[np.median(t) for t in r['times'].values()] for r in rows])
    print(list(rows[0]['times']),'median ms',np.median(x,0),'wins vs root',np.sum(x<x[:,0,None],0))
    print('median shots, instructions per shot, total',np.median([r['shots'] for r in rows]),np.median([r['gates'] for r in rows]),np.median([r['gates']*r['shots'] for r in rows]))
if __name__=='__main__':
    path=Path('pulse.json')
    if '--read' in sys.argv:summary(json.loads(path.read_text()));sys.exit()
    grids={name:Grid(d,b) for name,d,b in truth.CASES}
    data=json.load(open('stress.json'))[:288:24]
    rows=[run(grids[r['case']],r) for r in data];summary(rows)
    if '--save' in sys.argv:path.write_text(json.dumps(rows,separators=(',',':')))
    else:
        old=json.loads(path.read_text());assert len(old)==len(rows)
        for r,q in zip(rows,old):assert all(r[k]==q[k] for k in ('case','seed','n','inventory','shots','gates'))
