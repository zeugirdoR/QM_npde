"""Full host time for 1024 density queries. Device returns presimulated joint words instantly."""
import time,json,sys,platform
from pathlib import Path
import numpy as np
import large,routed,scales as sc,scale_gates as gates,study,truth,fast_control
from roots import Grid
def draw(g,n,policies,rng,pilot=None):
    s=np.sqrt(routed.pilot(n) if pilot is None else pilot);D=g.M
    T=large.position(g,s,'AB');routed.reflect(T,s);large.route(T,s)
    engine=sc.Engine(g,s)
    assert max(abs(routed.decode(g,T)-engine.base))<1.e-10
    out=[]
    for gain in policies:
        R=engine.fft(np.expm1(1j*sc.theta(g,gain))*engine.col)/np.sqrt(D)
        S=R-2*(R@engine.d)*engine.d
        P=np.empty((D,D))
        for i in range(0,D,96):
            j=slice(i,i+96)
            P[j]=abs(T[j]+R[j,None]*engine.Ju+engine.u[0]*S)**2
        a=P.ravel();np.cumsum(a,out=a);assert abs(a[-1]-1)<1.e-9
        z=np.searchsorted(a,rng.random(16*D)*a[-1],side='right')
        out.append(z//D+D*(z%D))
        del a,P
    return out
def run(g,name,N,seed):
    X=truth.data(name,g,N,seed);tr,va,n=g.split(X);L=16*g.M
    rng=np.random.default_rng(seed+192347)
    Q=rng.random((1024,g.d))
    seq=draw(g,tr,sc.policies(g,tr),rng)
    def freq(z):return np.bincount(gates.decode(g,z),minlength=g.M)/L
    j=int(np.argmin(sc.score(np.stack([freq(z) for z in seq]),va/va.sum())))
    final,one=draw(g,n,sc.policies(g,n)[[j,-1]],rng);seq.append(final)
    keys=['selector','direct_FFT','cpu_gain','cpu_cv','host_gain','host_cv','decode_only']
    times={k:[] for k in keys};counts={}
    def host(cv,log=False):
        jobs=iter(seq if cv else [one]);inv=[]
        def reply(code,shots):
            assert shots==L
            if log:inv.append(gates.gatecounts(code))
            return next(jobs)
        if cv:
            q,k=study.estimate(g,X,reply)
            assert k==j
        else:q=study.direct(g,X,reply)
        if log:
            assert len(inv)==(len(seq) if cv else 1)
            counts['cv' if cv else 'gain']=dict(jobs=inv,shots=L*len(inv),work=L*sum(sum(rec['counts'].values()) for rec in inv))
        return q
    for i in range(4):
        for key in rng.permutation(keys):
            start=time.perf_counter_ns()
            if key=='selector':p=fast_control.fit(g,X)
            elif key=='direct_FFT':
                n0=g.counts(X);dims=(g.B,)*g.d
                f=sc.moments(g,n0)*sc.gains(g,n0,0)[sc.bands(g)]
                p=np.fft.fftn(f.reshape(dims)).real.ravel().clip(min=0);p/=p.sum()
            elif key=='cpu_gain':p=study.direct(g,X)
            elif key=='cpu_cv':p=study.estimate(g,X)[0]
            elif key=='decode_only':p=freq(one)
            else:p=host(key=='host_cv')
            y=study.query(g,p,Q)
            ms=(time.perf_counter_ns()-start)*1.e-6
            assert y.size==1024 and min(y)>=0 and abs(p.sum()-1)<1.e-9
            if i:times[key].append(ms)
    for flag in [False,True]:assert np.array_equal(host(flag,True),freq(final if flag else one))
    print(name,N,'medians',np.round([np.median(x) for x in times.values()],4),flush=True)
    return dict(case=name,n=N,seed=seed,j=j,times=times,counts=counts)
def summary(rows):
    names=list(rows[0]['times'])
    x=np.array([[np.median(v) for v in a['times'].values()] for a in rows])
    print('method, median ms, number faster than selector')
    for k,med,win in zip(names,np.median(x,0),np.sum(x<x[:,0,None],0)):print(k,med,win)
    for k in ['gain','cv']:
        for field in ['shots','work']:
            y=[r['counts'][k][field] for r in rows];print(k,field,min(y),np.median(y),max(y))
if __name__=='__main__':
    path=Path('timing.json')
    if '--read' in sys.argv:summary(json.loads(path.read_text()));sys.exit()
    print(platform.platform(),platform.python_version());large.setup()
    rows=[run(Grid(d,b),law,N,321416704+100000*j+N) for j,(law,d,b) in enumerate(truth.CASES) for N in truth.SIZES]
    summary(rows)
    if '--save' in sys.argv:path.write_text(json.dumps(rows,separators=(',',':')))
    else:
        old=json.loads(path.read_text());assert len(rows)==len(old)
        for r,q in zip(rows,old):assert all(r[k]==q[k] for k in ('case','seed','n','j','counts'))
