"""Paired sector experiments on a previously tested suite and disjoint observations."""
from pathlib import Path
import numpy as np,sys,json,time
from scipy.stats import t
import sectors as st,model as m,truth
from roots import Grid
def interval(rows,key,base):
    groups={}
    for r in rows:groups.setdefault((r['case'],r['n']),[]).append(r['res'][key]-r['res'][base])
    x=np.array(list(groups.values()));u=x.var(axis=1,ddof=1)/x.shape[1]
    if not np.any(u):return np.repeat(x.mean(),3)
    se=np.sqrt(u.sum())/len(u);df=u.sum()**2/np.sum(u*u/(x.shape[1]-1));h=t.ppf(.975,df)*se
    return np.array([x.mean(),x.mean()-h,x.mean()+h])
def two(g,N,seed):
    rng=np.random.default_rng(seed);X=rng.random((N,g.d))
    lo=np.zeros(N);hi=np.ones(N)
    for _ in range(52):
        u=(lo+hi)/2
        keep=(u+.52*np.sin(2*np.pi*u)/(2*np.pi)+.40*np.sin(4*np.pi*u)/(4*np.pi))<X[:,-1]
        lo=np.where(keep,u,lo);hi=np.where(keep,hi,u)
    X[:,-1]=((lo+hi)/2+X[:,:-1].sum(1))%1
    return X
def weights(g):
    def integrate(n):
        y=2*np.pi*np.arange(4096)/4096
        a=np.fft.rfft(np.sqrt(1+.52*np.cos(y)+.4*np.cos(2*y))).real/len(y)
        k=np.arange(1,n+1)
        centers=(((np.arange(g.M)[:,None]>>(np.arange(g.d)*g.bits))&(g.B-1))+.5)/g.B
        z=centers[:,-1]-centers[:,:-1].sum(1)
        return (a[0]+2*np.cos(2*np.pi*z[:,None]*k)@(a[k]*np.sinc(k/g.B)**g.d))/np.sqrt(g.M)
    a=integrate(64);assert np.max(abs(a-integrate(128)))<1.e-12
    return np.tile(a,(8,1))
CASES=truth.CASES+[('harmonics',4,3)]
RATIOS=(16,1024,8192,32768,131072)
def oldfit(g,s2,s0,h):
    P,_=m.planes(g,s0,h)
    return m.Engine(g,s2).evaluate(m.rotation(P,.25))
def fit_all(g,X,tau=.25):
    s,b,s0,h=st.pilots(g,X)
    f=st.learn(g,s,b).build(s)
    F=st.learn(g,s0,h).build(s)
    A,B=f.factors(tau)
    q=st.fold(g,A,B)
    sim=f.law(tau,order='exact')
    nz=st.learn(g,s,b,True).build(s).law(tau)
    if len(f.c):
        y=s*np.cos(tau*f.c[0])+f.p[0]*np.sin(tau*f.c[0])
    else:y=s
    models=dict(root=s*s,old=oldfit(g,s,s0,h*h),raw=F.law(tau),mean=st.norm2(b),
          blend=st.norm2((1-tau)*s+tau*b),local=st.norm2(y),
          tangent=st.norm2(s+tau*f.tangent()),column=st.norm2(B[:,0]@A),
          ideal=sim,device=q,nz=nz,reverse=f.law(-tau))
    tail=1.-np.linalg.norm(B[:,0]@A)**2
    return models,dict(move=float(np.linalg.norm(s-np.sqrt(q))/np.sqrt(2)),
          tail=float(max(0.,tail)),strength=float(f.c[0] if len(f.c) else 0.),
          drop=float(st.score(s*s,b)-st.score(q,b)),product_H=float(np.linalg.norm(np.sqrt(q)-np.sqrt(sim))/np.sqrt(2)))
def trial(g,case,n,seed,W,old=None):
    X=two(g,n,seed) if case=='harmonics' else truth.data(case,g,n,seed)
    methods,info=fit_all(g,X)
    H=lambda v:truth.assess(v,W)['H']
    q=methods['device'];res={k:H(v) for k,v in methods.items()}
    if old is not None:
        assert abs(old['res']['root']-res['root'])<1.e-9 and abs(old['res']['fixed']-res['old'])<1.e-9
    rng=np.random.default_rng(seed+248053)
    for r in RATIOS:
        L=g.M*r
        res['shot'+str(r)]=np.mean([H(rng.multinomial(L,q)/L) for _ in range(6)])
    h=lambda p:np.sqrt(np.maximum(0,1-W@np.sqrt(p)))
    quad=h(q)-h(methods['root'])
    return dict(case=case,n=n,seed=seed,res=res,info=info,quad=quad.tolist())
def read(path):return json.loads(Path(path).read_text())
def summary(allrows):
    for title,rows in [('6-family benchmark',allrows[:288]),('extra harmonics',allrows[288:])]:
        if not rows:continue
        print(title,len(rows),'mean H, paired difference relative to root, 95% interval, wins/ties/losses')
        for k in rows[0]['res']:
            d=np.array([r['res'][k]-r['res']['root'] for r in rows])
            print(k,'%.10f'%np.mean([r['res'][k] for r in rows]),interval(rows,k,'root').round(10),sum(d< -1.e-12),sum(abs(d)<=1.e-12),sum(d>1.e-12))
        for l in ['old','mean','blend','local','tangent','column','ideal','nz','reverse']:
            print('device minus',l,interval(rows,'device',l))
        for k in rows[0]['info']:
            y=np.array([r['info'][k] for r in rows])
            print(k,'min mean median max, number positive',y.min(),y.mean(),np.median(y),y.max(),sum(y>1.e-13))
        print('quadrature SE',np.std(np.mean([r['quad'] for r in rows],0),ddof=1)/np.sqrt(8))
        for c in dict.fromkeys(r['case'] for r in rows):
            s=[r for r in rows if r['case']==c]
            print(c,'device-root',interval(s,'device','root'),'device-old',interval(s,'device','old'))
def run():
    new='--new' in sys.argv;path=Path('fresh.json' if new else 'matched.json')
    if '--read' in sys.argv:summary(read(path));return
    ref=read('stress.json')
    oldseeds=set(r['seed'] for r in ref+read('first.json')+read('second.json'))
    rows=[];start=time.time()
    for i,(name,d,b) in enumerate(CASES):
        g=Grid(d,b);W=weights(g) if name=='harmonics' else truth.continuous_weights(name,g)
        for n in truth.SIZES:
            for j in range(24):
                old=ref[len(rows)];assert (old['case'],old['n'])==(name,n)
                seed=1952837030+i*100000+n+j*47 if new else old['seed']
                if new:assert seed not in oldseeds
                rows.append(trial(g,name,n,seed,W,None if new else old))
        print(name,len(rows),round(time.time()-start,2),flush=True)
    summary(rows)
    if '--save' in sys.argv:path.write_text(json.dumps(rows,separators=(',',':')))
    else:
        check=read(path);assert len(rows)==len(check)
        for a,b in zip(rows,check):
            assert a['seed']==b['seed'] and max(abs(y-b['res'][k]) for k,y in a['res'].items())<1.e-9
if __name__=='__main__':run()
