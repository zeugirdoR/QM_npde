"""Full timing of the validation rule on one observation set per replication stratum.
All paired words are produced out of band, so the measured host assumes an instant device."""
import numpy as np,sys,json,time
from pathlib import Path
from roots import Grid,validation_loss
import controller as c,wide_echo,truth,routed,fast_control,trials,protected,echo_gates as gates
RULES=['base','weak','AB','BA','reflected']
def config(k):return ('AB',True) if k=='reflected' else (k,False)
def split(g,X):
    tr,va,n=g.split(X)
    keys=['fourier','cosine','empirical']+list(range(g.bits))
    d={k:fast_control._candidate(g,tr,k) for k in keys}
    j=min(keys,key=lambda k:validation_loss(d[k],va))
    return d[j],va,fast_control._candidate(g,n,j)
def estimate(g,X,backend=None):
    pilot,va,refit=split(g,X)
    def law(p,k):
        mode,reflect=config(k)
        if backend is None:
            if k=='base':return p
            return protected.law(g,np.sqrt(p),mode,reflect=reflect)
        T=16*g.M
        code=gates.compile(g,np.sqrt(p),mode,reflect=reflect)
        return c.histogram(g,backend(code,T),T)
    vals={k:law(pilot,k) for k in RULES}
    best=min(RULES,key=lambda k:validation_loss(vals[k],va))
    return law(refit,best),best
def generate(g,p,keys,rng):
    s=np.sqrt(p);out={};L=16*g.M
    def draw(U):
        prob=abs(U.ravel())**2
        np.cumsum(prob,out=prob)
        z=np.searchsorted(prob,rng.random(L)*prob[-1],side='right')
        return z//g.M+g.M*(z%g.M)
    if 'base' in keys:out['base']=rng.choice(g.M,L,p=p)
    for mode in ('weak','AB','BA'):
        if mode not in keys and not (mode=='AB' and 'reflected' in keys):continue
        W=wide_echo.position(g,s,mode)
        if mode in keys:out[mode]=draw(wide_echo.route(W.copy(),s))
        if mode=='AB' and 'reflected' in keys:
            routed.reflect(W,s);out['reflected']=draw(wide_echo.route(W,s))
    return out
def run(g,case,n,seed):
    rng=np.random.default_rng(seed+741690);X=truth.data(case,g,n,seed);Q=rng.random((1024,g.d))
    p,va,q=split(g,X);L=16*g.M
    src=generate(g,p,RULES,rng)
    best=min(RULES,key=lambda k:validation_loss(c.histogram(g,src[k],L),va))
    jobs=[src[k] for k in RULES]+[generate(g,q,[best],rng)[best]]
    def compiled(record=False):
        inv=[];feed=iter(jobs)
        def replay(code,shots):
            assert shots==L
            if record:inv.append(gates.gatecounts(code))
            return next(feed)
        y,key=estimate(g,X,replay)
        assert key==best
        return y,inv
    times=[[],[],[]]
    for i in range(4):
        for j in rng.permutation(3):
            t=time.perf_counter_ns()
            if j==0:prob=fast_control.fit(g,X)
            elif j==1:prob,k=estimate(g,X)
            else:prob,_=compiled()
            val=c.query(g,prob,Q)
            dt=(time.perf_counter_ns()-t)*1.e-6
            assert len(val)==1024 and min(val)>=0 and abs(sum(prob)-1)<1.e-9
            if i:times[j].append(dt)
    _,inv=compiled(True);assert len(inv)==6
    rec=dict(seed=seed,n=n,case=case,exact=k,measured=best,times=times,jobs=inv,shots=6*L,work=sum(sum(y['counts'].values())*L for y in inv))
    print(case,n,'choices',k,best,'median ms',np.round(np.median(times,1),4),flush=True)
    return rec
def summary(r):
    ms=np.median([x['times'] for x in r],axis=2)
    print('selector, exact CPU adaptive, instant-backend adaptive host',np.median(ms,axis=0))
    print('host wins vs selector',sum(ms[:,2]<ms[:,0]),'median shots and instructions',np.median([x['shots'] for x in r]),np.median([x['work'] for x in r]))
if __name__=='__main__':
    f=Path('adaptive_time.json')
    if '--read' in sys.argv:summary(json.loads(f.read_text()));sys.exit()
    wide_echo.setup()
    r=[run(Grid(d,b),name,N,703286000+j*100000+N) for j,(name,d,b) in enumerate(truth.CASES) for N in truth.SIZES]
    summary(r)
    if '--save' in sys.argv:f.write_text(json.dumps(r,separators=(',',':')))
    else:
        old=json.loads(f.read_text());assert len(r)==len(old)
        for a,b in zip(r,old):assert all(a[k]==b[k] for k in a if k!='times')
