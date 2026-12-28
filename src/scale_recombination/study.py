"""Reproducible paired tests. Truth appears only in evaluation."""
from pathlib import Path
from collections import Counter
import numpy as np,json,sys,time
from scipy.stats import t
import truth,fast_control,scales as sc,routed
from roots import Grid

def estimate(g,X,backend=None):
    """Choose scale settings by the exact self-dual validation score on predicted histograms."""
    tr,va,n=g.split(X)
    def laws(a,policies):
        s=np.sqrt(sc.pilot(a))
        if backend is None:
            solver=sc.Engine(g,s)
            return np.stack([solver.predict(v) for v in policies])
        return np.stack([measure(g,s,v,backend) for v in policies])
    y=laws(tr,sc.policies(g,tr))
    k=int(np.argmin(sc.score(y,va/va.sum())))
    v=sc.policies(g,n)[k]
    return laws(n,[v])[0],k
def measure(g,s,gain,backend,L=None,mode='AB',reflect=True,literal=False):
    import scale_gates as gates
    if L is None:L=16*g.M
    code=gates.compile(g,s,sc.theta(g,gain),mode,reflect,literal)
    z=np.asarray(backend(code,L))
    if z.ndim!=1 or len(z)!=L or L<=0:raise ValueError('All joint measurement words must be returned.')
    return np.bincount(gates.decode(g,z),minlength=g.M)/L
def direct(g,X,backend=None,mode='AB',reflect=True):
    counts=g.counts(X);gain=sc.gains(g,counts);s=np.sqrt(sc.pilot(counts))
    if backend is None:return sc.Engine(g,s,mode,reflect).predict(gain)
    return measure(g,s,gain,backend,mode=mode,reflect=reflect)
def query(g,p,Q):return g.M*p[g.labels(Q)]

def run(g,W,case,N,seed,old=None):
    X=truth.data(case,g,N,seed);tr,va,n=g.split(X)
    H=lambda q:truth.assess(q,W)['H']
    ctrl=fast_control.fit(g,X);s=np.sqrt(sc.pilot(n));fit=sc.Engine(g,s)
    policy=sc.policies(g,n);train=sc.policies(g,tr);K=len(policy)
    V=sc.Engine(g,np.sqrt(sc.pilot(tr)));a=np.stack([V.predict(v) for v in train])
    h=va/va.sum();score=sc.score(a,h);k=int(np.argmin(score))
    v=policy[-1]
    cache={0:fit.predict(policy[0]),K-1:fit.predict(v)}
    def f(j):
        if j not in cache:cache[j]=fit.predict(policy[j])
        return cache[j]
    # The simpler control also receives exactly the same strength profiles and validation split.
    fclass,root=sc.classical(g,n)
    dims=(g.B,)*g.d
    def normalized_filter(s,gain):
        y=np.fft.fftn(np.fft.ifftn(s.reshape(dims))*gain[sc.bands(g)].reshape(dims)).real.ravel()
        return y*y/(y@y)
    s0=np.sqrt(sc.pilot(tr))
    classical_k=int(np.argmin(sc.score(np.stack([normalized_filter(s0,p) for p in train]),h)))
    res={'selector':H(ctrl),'pilot':H(s*s),'empirical':H(n/N),
         'linear':H(fclass),'root':H(root),'root_cv':H(normalized_filter(s,policy[classical_k])),
         'raw_exact':H(f(0)),'plug_exact':H(f(K-1)),'cv_exact':H(f(k))}
    C=sc.Engine(g,s,'base',False)
    res['phase_only']=H(C.predict(v))
    if old is not None:
        assert abs(old['res']['sel_base'][0]-res['selector'])<1.e-10
        assert abs(old['res']['root_reflected'][0]-res['raw_exact'])<1.e-10
        res['weak_shrink']=H(sc.Engine(g,s,'AB',False).predict(v))
        res['old16']=old['res']['root_reflected'][1]
        res['old128']=old['res']['root_reflected'][2]
        res['base16']=old['res']['root_base'][1]
    rng=np.random.default_rng(seed+2758201)
    def trial(L):
        vals=[];keys=[]
        for rep in range(6):
            # One new measurement run for each candidate and a disjoint run for final readout.
            y=np.stack([rng.multinomial(L,q)/L for q in a])
            j=int(np.argmin(sc.score(y,h)));keys.append(j)
            vals.append([H(f(j)),H(rng.multinomial(L,f(j))/L),H(rng.multinomial(L,f(K-1))/L)])
        return np.mean(vals,0),keys
    choice={}
    for ratio in ([16,128] if old is not None else [16]):
        z,keys=trial(ratio*g.M);suffix=str(ratio)
        res['cv_sel'+suffix],res['cv'+suffix],res['plug'+suffix]=map(float,z)
        choice[suffix]=keys
    return dict(seed=seed,case=case,n=N,K=K,gains=v.tolist(),exact=k,chosen=policy[k].tolist(),classical=classical_k,shots=choice,res=res)

def interval(rows,key,base):
    groups={}
    for r in rows:groups.setdefault((r['case'],r['n']),[]).append(r['res'][key]-r['res'][base])
    x=np.array(list(groups.values()));u=x.var(axis=1,ddof=1)/x.shape[1]
    if not np.any(u):return [x.mean()]*3
    se=np.sqrt(u.sum())/len(u);df=u.sum()**2/np.sum(u*u/(x.shape[1]-1));h=t.ppf(.975,df)*se
    return np.round([x.mean(),x.mean()-h,x.mean()+h],8)
def summary(rows):
    print(len(rows),'datasets: mean H, stratified paired difference from selector with 95% interval, wins')
    for k in rows[0]['res']:
        y=np.mean([r['res'][k] for r in rows])
        print(k,round(y,7),interval(rows,k,'selector'),sum(r['res'][k]<r['res']['selector'] for r in rows))
    for x,y in [('plug_exact','raw_exact'),('cv_exact','raw_exact'),('cv_exact','root_cv'),('plug_exact','phase_only'),('plug_exact','root'),('plug_exact','pilot')]:
        print(x,'minus',y,interval(rows,x,y))
    print('ideal gains identity / plug / total',sum(r['exact']==0 for r in rows),sum(r['exact']==r['K']-1 for r in rows),len(rows))
    print('sampled identity / plug / total',sum(i==0 for r in rows for i in r['shots']['16']),sum(i==r['K']-1 for r in rows for i in r['shots']['16']),len(rows)*6)
    for c,d,b in truth.CASES:
        s=[r for r in rows if r['case']==c]
        print(c,'selector/pilot/plug exact/cv exact/cv16',np.round([np.mean([r['res'][k] for r in s]) for k in ['selector','pilot','plug_exact','cv_exact','cv16']],6))
        print('mean plugin gains',np.mean([r['gains'][1:] for r in s],0).round(4))
def study(matched):
    path=Path('matched.json' if matched else 'fresh.json')
    if '--read' in sys.argv:summary(json.loads(path.read_text()));return
    prev=json.load(open('trials.json'))[0]
    rows=[];start=time.time()
    for j,(name,d,b) in enumerate(truth.CASES):
        g=Grid(d,b);W=truth.continuous_weights(name,g)
        for N in truth.SIZES:
            for i in range(6 if matched else 24):
                old=prev[len(rows)] if matched else None
                seed=old['seed'] if matched else 321416704+j*100000+N+i*19
                rows.append(run(g,W,name,N,seed,old))
        print(name,len(rows),round(time.time()-start,2),flush=True)
    summary(rows)
    if '--save' in sys.argv:path.write_text(json.dumps(rows,separators=(',',':')))
    else:
        old=json.loads(path.read_text());assert len(old)==len(rows)
        for x,y in zip(old,rows):
            assert all(x[k]==y[k] for k in ('seed','n','exact','chosen','shots','case'))
            for k in x['res']:assert abs(x['res'][k]-y['res'][k])<1.e-10
if __name__=='__main__':study('--matched' in sys.argv)
