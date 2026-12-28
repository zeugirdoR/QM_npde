"""From the same rows to 1024 density lookups. Instant device replies are generated out of band."""
import json,time,sys,platform
from pathlib import Path
import numpy as np
import model as m,truth,sampler,pair_gates as pg
from roots import Grid
def programs(g,s,P):
    # Generate one QASM template. The multiply-controlled rotations are the only
    # ones controlled on the very last scratch wire, and occur with opposite signs.
    text=pg.compile(g,s,P);tag='cx q[%d],q[0];'%(4*g.m-3)
    lines=text.splitlines(keepends=True);start=[0]
    for l in lines:start.append(start[-1]+len(l))
    hits=[i-1 for i,l in enumerate(lines) if l.strip()==tag]
    assert len(hits)==2*len(P)
    pieces=[];v=[];a=0
    for i in hits:
        assert lines[i].startswith('ry(')
        j=start[i]+3;k=start[i]+lines[i].index(')')
        pieces.append(text[a:j]);v.append(float(text[j:k]));a=k
    pieces.append(text[a:])
    for angle in m.STEPS[1:]:
        yield ''.join(part+format(y*angle,'.17e') for part,y in zip(pieces,v))+pieces[-1]
def seq(g,X,reply,compile_code=True):
    p,q,h=m.pilot(g,X);s=np.sqrt(p);P,mag=m.planes(g,s,h);L=16*g.M
    if not P:return q,0
    def decode(code):return np.bincount(pg.decode(g,reply(code,L)),minlength=g.M)/L
    codes=programs(g,s,P) if compile_code else [None]*(len(m.STEPS)-1)
    A=np.vstack([p]+[decode(code) for code in codes])
    j=m.optimum(m.val(A,h))
    if j==0:return q,0
    return decode(pg.compile(g,np.sqrt(q),m.rotation(P,m.STEPS[j])) if compile_code else None),j
def payload(g,X,rng):
    p,q,h=m.pilot(g,X);s=np.sqrt(p);P,mag=m.planes(g,s,h);L=16*g.M
    if not P:return [],0,q
    def draw(s,x):
        t=m.kernel(g,s,m.rotation(P,x))
        return sampler.sample(g,s,t,L,rng)
    jobs=[draw(s,x) for x in m.STEPS[1:]]
    mass=lambda w:np.bincount(pg.decode(g,w),minlength=g.M)/L
    A=np.vstack([p]+[mass(y) for y in jobs]);j=m.optimum(m.val(A,h))
    if j:jobs.append(draw(np.sqrt(q),m.STEPS[j]))
    return jobs,j,mass(jobs[-1]) if j else q
def trial(g,name,N,seed):
    rng=np.random.default_rng(seed+150123)
    X=truth.data(name,g,N,seed);Q=rng.random((1024,g.d));jobs,k,mass=payload(g,X,rng);inv=[]
    def reply_mode(compile_code,record=False):
        it=iter(jobs)
        def reply(code,L):
            if record:inv.append(pg.gatecounts(code))
            z=next(it);assert len(z)==L
            return z
        p,j=seq(g,X,reply,compile_code)
        assert j==k and next(it,None) is None
        return p
    names=['root','classical_update','exact_cross','host','free_compilation']
    times={n:[] for n in names}
    for rep in range(4):
        for name0 in rng.permutation(names):
            t=time.perf_counter_ns()
            if name0=='root':p=m.pilot(g,X)[1]
            elif name0=='exact_cross':p,j=m.fit(g,X)
            elif name0=='classical_update':p=m.fit(g,X,control=True)[0]
            else:p=reply_mode(name0=='host')
            y=m.query(g,p,Q)
            elapsed=(time.perf_counter_ns()-t)*1.e-6
            assert min(y)>=0 and abs(p.sum()-1)<1.e-9
            if name0 in ('host','free_compilation'):assert np.array_equal(p,mass)
            if rep:times[name0].append(elapsed)
    assert np.array_equal(reply_mode(True,True),mass)
    work=sum(sum(z['counts'].values()) for z in inv)*16*g.M
    print(name,N,'step indices CPU and device',j,k,'ms',np.round([np.median(t) for t in times.values()],4),flush=True)
    return dict(case=name,n=N,seed=seed,times=times,jobs=inv,exact=j,measured=k,work=work,shots=len(jobs)*16*g.M)
def report(rows):
    x=np.array([[np.median(t) for t in r['times'].values()] for r in rows])
    print('methods',list(rows[0]['times']),'median ms',np.median(x,0),'wins vs root',np.sum(x<x[:,0,None],0))
    print('median shots / logical gate applications',np.median([r['shots'] for r in rows]),np.median([r['work'] for r in rows]))
    print('number of cases with no gates',sum(not r['work'] for r in rows))
if __name__=='__main__':
    path=Path('runtime.json')
    if '--read' in sys.argv:report(json.loads(path.read_text()));sys.exit()
    print(platform.platform(),platform.python_version())
    grids={name:Grid(d,b) for name,d,b in truth.CASES}
    old=json.loads(Path('first.json').read_text())[::24]
    rows=[trial(grids[r['case']],r['case'],r['n'],r['seed']) for r in old];report(rows)
    for a,b in zip(rows,old):assert a['exact']==b['j']
    if '--save' in sys.argv:path.write_text(json.dumps(rows,separators=(',',':')))
    else:
        prev=json.loads(path.read_text());assert len(prev)==len(rows)
        for r,q in zip(rows,prev):assert all(r[k]==q[k] for k in ('seed','n','case','jobs','exact','measured'))
