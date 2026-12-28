"""Strong pilot retained exactly as a bypass. Timing excludes the cost of quantum jobs."""
import sys,json,time
from pathlib import Path
import numpy as np
import scales as sc,scale_gates as gates,large,fast_control,timing,strong,study,truth
from roots import Grid
def fit(g,X,backend=None,ratio=16):
    p,q,rule,tr,va,n=strong.split(g,X)
    def laws(s,items):
        amp=np.sqrt(s)
        if backend is None:
            e=sc.Engine(g,amp)
            return [e.predict(u) for u in items]
        return [study.measure(g,amp,v,backend,L=g.M*ratio) for v in items]
    A=np.vstack([p]+laws(p,sc.policies(g,tr)))
    k=int(np.argmin(sc.score(A,va/va.sum())))
    if k==0:return q,k
    return laws(q,[sc.policies(g,n)[k-1]])[0],k
def run(g,src):
    name,N,seed=src['case'],src['n'],src['seed']
    X=truth.data(name,g,N,seed);p,q,rule,tr,va,n=strong.split(g,X)
    rng=np.random.default_rng(seed+87412);Q=rng.random((1024,g.d));L=16*g.M
    seq=timing.draw(g,tr,sc.policies(g,tr),rng,p)
    freq=lambda z:np.bincount(gates.decode(g,z),minlength=g.M)/L
    a=np.vstack([p]+list(map(freq,seq)));k=int(np.argmin(sc.score(a,va/va.sum())))
    if k:seq+=timing.draw(g,n,[sc.policies(g,n)[k-1]],rng,q)
    inv=[]
    def replay(record=False):
        stream=iter(seq)
        def send(code,shots):
            assert shots==L
            if record:inv.append(gates.gatecounts(code))
            return next(stream)
        v,key=fit(g,X,send)
        assert k==key
        return v
    times={k:[] for k in ['selector','CPU_hybrid','host_hybrid']}
    for i in range(4):
        for u in rng.permutation(list(times)):
            t=time.perf_counter_ns()
            if u=='selector':y=fast_control.fit(g,X)
            elif u=='CPU_hybrid':y,j=fit(g,X)
            else:y=replay()
            v=study.query(g,y,Q);ms=(time.perf_counter_ns()-t)*1e-6
            assert len(v)==1024 and min(v)>=0 and abs(y.sum()-1)<1.e-9
            if i:times[u].append(ms)
    assert j==src['exact']
    assert np.array_equal(replay(True),freq(seq[-1]) if k else q)
    print(name,N,'choices',j,k,'medians ms',np.round([np.median(v) for v in times.values()],4),flush=True)
    return dict(case=name,n=N,seed=seed,exact=j,measured=k,times=times,counts=inv,work=L*sum(sum(y['counts'].values()) for y in inv),shots=L*len(seq))
def summary(rows):
    x=np.array([[np.median(v) for v in a['times'].values()] for a in rows])
    print(list(rows[0]['times']),'median ms',np.median(x,0),'wins',np.sum(x<x[:,0,None],0))
    print('median shots, gates',np.median([a['shots'] for a in rows]),np.median([a['work'] for a in rows]))
if __name__=='__main__':
    path=Path('hybrid.json')
    if '--read' in sys.argv:summary(json.loads(path.read_text()));sys.exit()
    large.setup();src=json.loads(Path('strong.json').read_text())
    dims={c:Grid(d,b) for c,d,b in truth.CASES}
    rows=[run(dims[r['case']],r) for r in src[::24]];summary(rows)
    if '--save' in sys.argv:path.write_text(json.dumps(rows,separators=(',',':')))
    else:
        old=json.loads(path.read_text());assert len(rows)==len(old)
        for r,q in zip(rows,old):assert all(r[k]==q[k] for k in ('case','seed','n','exact','measured','counts','shots','work'))
