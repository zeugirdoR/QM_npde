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
import live as l
from concurrent.futures import ProcessPoolExecutor
CASES=truth.CASES+[('harmonics',4,3)]
RATIOS=(16,1024,8192,32768,131072)
def read(path):return json.loads(Path(path).read_text())
def data(g,case,n,seed):
    return two(g,n,seed) if case=='harmonics' else truth.data(case,g,n,seed)
def generate(g,X):
    s,b,_,_=st.pilots(g,X);v=l.norm(b)
    h=st.learn(g,s,b).build(s)
    z=l.vector(g,s,v);A,B=l.factors(g,s,v,z)
    q=l.fold(g,A,B)
    x=l.vector(g,s,v,rounds=1);C,E=l.factors(g,s,v,x)
    q1=l.fold(g,C,E)
    P=dict(root=s*s,previous=h.law(),blend=st.norm2(.75*s+.25*b),
           unit_blend=st.norm2(.75*s+.25*v),mean=v*v,first=q1,
           single=l.law(g,s,v,masked=False),
           frozen=l.law(g,s,v,frozen=True),live=q)
    def overlap(F,R):return abs((F@v)@R[:,0])
    lifted=overlap(A,B);lift1=overlap(C,E)
    fid=np.sqrt(q)@v;fid1=np.sqrt(q1)@v
    assert min(fid-lifted,fid1-lift1)>-1.e-10
    info=dict(rank_bound=len(A),p0=float(s@v),gain=float(fid-s@v),gain2=float(fid-fid1),
              lift_gain=float(lifted-s@v),slack1=float(fid1-lift1),slack=float(fid-lifted),
              movement=float(np.linalg.norm(np.sqrt(q)-s)/np.sqrt(2)),
              refresh_H=float(np.linalg.norm(np.sqrt(q)-np.sqrt(P['frozen']))/np.sqrt(2)))
    return P,info
def trial(g,case,n,seed,W,old=None):
    X=data(g,case,n,seed)
    P,info=generate(g,X)
    H=lambda q:truth.assess(q,W)['H']
    res={key:H(p) for key,p in P.items()}
    if old is not None:
        for a,b in [('root','root'),('previous','device'),('blend','blend')]:
            assert abs(res[a]-old['res'][b])<1e-9
    rng=np.random.default_rng(seed+443889)
    for ratio in RATIOS:
        L=ratio*g.M
        res['shot'+str(ratio)]=float(np.mean([H(rng.multinomial(L,P['live'])/L) for j in range(6)]))
    h=lambda p:np.sqrt(np.maximum(0,1-W@np.sqrt(p)))
    quad=(h(P['live'])-h(P['blend'])).tolist()
    return dict(case=case,n=n,seed=seed,res=res,info=info,quad=quad)
def summary(rows):
    for title,group in [('Main',rows[:288]),('Extra harmonics',rows[288:])]:
        if not group:continue
        print(title,len(group),'mean H, paired method minus blend, nominal 95% interval, wins, losses')
        for k in group[0]['res']:
            v=np.array([r['res'][k] for r in group]);w=np.array([r['res']['blend'] for r in group])
            print(k,'%.10f'%v.mean(),interval(group,k,'blend'),sum(v<w-1.e-12),sum(v>w+1.e-12))
        for k in ['root','previous','single','frozen','first','unit_blend']:
            print('live minus',k,interval(group,'live',k))
        for k in group[0]['info']:
            v=np.array([r['info'][k] for r in group])
            print(k,'mean median min max positive',v.mean(),np.median(v),v.min(),v.max(),sum(v>1.e-13))
        print('quadrature SE',np.std(np.mean([r['quad'] for r in group],0),ddof=1)/np.sqrt(8))
        for c in dict.fromkeys(r['case'] for r in group):
            rr=[r for r in group if r['case']==c]
            print(c,'live-blend',interval(rr,'live','blend'),'live-frozen',interval(rr,'live','frozen'))
def batch(task):
    i,n,j0,new=task
    case,d,b=CASES[i];g=Grid(d,b)
    ref=read('fresh.json');W=weights(g) if case=='harmonics' else truth.continuous_weights(case,g)
    ans=[]
    for j in range(j0,j0+12):
        old=ref[48*i+(0 if n==4096 else 24)+j];assert (old['case'],old['n'])==(case,n)
        seed=1219252060+i*200000+n+j*79 if new else old['seed']
        ans.append(trial(g,case,n,seed,W,None if new else old))
    return ans
def run():
    new='--new' in sys.argv
    file=Path('new.json' if new else 'repeat.json')
    if '--read' in sys.argv:summary(read(file));return
    jobs=[(i,n,j,new) for i in range(len(CASES)) for n in truth.SIZES for j in (0,12)]
    start=time.perf_counter();rows=[]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for a in pool.map(batch,jobs):
            rows+=a
            print(a[0]['case'],len(rows),round(time.perf_counter()-start,2),flush=True)
    if new:assert len(set(r['seed'] for r in rows+read('fresh.json')))==672
    if '--save' in sys.argv:file.write_text(json.dumps(rows,separators=(',',':')))
    else:
        stored=read(file);assert len(rows)==len(stored)
        for r,t in zip(rows,stored):
            assert r['seed']==t['seed'] and max(abs(t['res'][k]-v) for k,v in r['res'].items())<1.e-9
    summary(rows)
if __name__=='__main__':run()
