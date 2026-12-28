"""New seeds, a deliberately two-scale population and high shot budgets after the main study."""
import numpy as np,sys,json,time
from pathlib import Path
from roots import Grid
import model as m,truth,benchmark as bench
from scipy.stats import t
RATIOS=(16,8192,32768,131072)
# Two distinct nonzero dyadic shells, all proper marginals uniform.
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
def trial(g,name,N,seed,W):
    X=two(g,N,seed) if name=='harmonics' else truth.data(name,g,N,seed)
    p,q,h=m.pilot(g,X);s=np.sqrt(p);s2=np.sqrt(q)
    P,mag=m.planes(g,s,h);A=m.laws(g,s,P);B=m.laws(g,s2,P)
    j=m.optimum(m.val(A,h))
    L=np.array([0,1.e-5,1.e-4,1.e-3,1.e-2,.1])
    y=(1-L[:,None])*p+L[:,None]/g.M
    l=m.optimum(m.val(y,h))
    # Matched unentangled real first-column approximation, at the same fixed angle.
    rot=m.rotation(P,.25);rev=m.rotation(P,-.25)
    engine=m.Engine(g,s2);classical=engine.evaluate(rot,True);reverse=engine.evaluate(rev)
    rng=np.random.default_rng(seed+475670)
    H=lambda y:truth.assess(y,W)['H']
    res=dict(root=H(q),adaptive=H(B[j]),fixed=H(B[3]),control=H(classical),
             mixture=H((1-L[l])*q+L[l]/g.M),reverse=H(reverse),even=H(.5*(reverse+B[3])))
    def sample(a):return rng.multinomial(n,a)/n
    for ratio in RATIOS:
        n=ratio*g.M
        res['shot'+str(ratio)]=np.mean([H(sample(B[3])) for _ in range(6)])
    # Both arms of the comparison use the same observation-based reference.
    Hs=lambda y:np.sqrt(np.maximum(0.,1-W@np.sqrt(y)))
    return dict(case=name,n=N,seed=seed,planes=len(P),j=j,smooth=l,
                quad=(Hs(B[3])-Hs(q)).tolist(),res=res)
def summary(out):
    for label,rows in [('replication',[x for x in out if x['case']!='harmonics']),('two-scale',[x for x in out if x['case']=='harmonics'])]:
        print(label,len(rows),'zero planes',sum(not x['planes'] for x in rows))
        for key in rows[0]['res']:
            d=np.array([r['res'][key]-r['res']['root'] for r in rows])
            print(key,'%.9f'%np.mean([r['res'][key] for r in rows]),bench.interval(rows,key,'root').round(9),sum(d< -1e-12),sum(abs(d)<=1e-12),sum(d>1e-12))
        for k in ['control','mixture','reverse','even','adaptive']:print('fixed minus',k,bench.interval(rows,'fixed',k))
        for name in dict.fromkeys(r['case'] for r in rows):
            f=[r for r in rows if r['case']==name]
            print(name,'fixed minus root',bench.interval(f,'fixed','root'))
        print('mean shots for fixed 32768 per cell',np.mean([32768*(256 if x['case']=='curve' else 4096) for x in rows]))
        print('SE across the integration replicates',np.array([a['quad'] for a in rows]).mean(0).std(ddof=1)/np.sqrt(8))
if __name__=='__main__':
    path=Path('stress.json')
    if '--read' in sys.argv:summary(json.loads(path.read_text()));sys.exit()
    old=set(a['seed'] for label in ['first','second'] for a in json.load(open(label+'.json')))
    out=[];t0=time.time()
    for i,(name,d,b) in enumerate(truth.CASES+[('harmonics',4,3)]):
        g=Grid(d,b);W=weights(g) if name=='harmonics' else truth.continuous_weights(name,g)
        for N in truth.SIZES:
            for j in range(24):
                seed=1583487000+100000*i+N+31*j
                assert seed not in old;old.add(seed)
                out.append(trial(g,name,N,seed,W))
        print(name,len(out),round(time.time()-t0,2),flush=True)
    summary(out)
    if '--save' in sys.argv:path.write_text(json.dumps(out,separators=(',',':')))
    else:
        prev=json.loads(path.read_text());assert len(prev)==len(out)
        for a,b in zip(out,prev):
            assert a['seed']==b['seed'] and a['j']==b['j']
            assert max(abs(b['res'][k]-v) for k,v in a['res'].items())<1.e-9
