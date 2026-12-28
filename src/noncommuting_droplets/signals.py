"""Additional known-correlation tests with no ordinary lower-order effects."""
import numpy as np,truth,study as sc,estimator as est,echo
from roots import Grid
from math import pi
PHASES=(0.,.07,.18,.38,.65,1.,1.36,pi/2)
TESTS=[('cyclic',p) for p in PHASES]+[('mixed',r) for r in (0.,.04,.12,.30)]
def centers(g):
    return (((np.arange(g.M)[:,None]>>(np.arange(g.d)*g.bits))&(g.B-1))+.5)/g.B
def weights(g,phi):
    y=centers(g);t=2*pi*(y[:,-1]-y[:,:-1].sum(1))-phi
    def integral(N):
        k=np.arange(1,N+1)
        a=np.fft.rfft(np.sqrt(1+.85*np.cos(2*pi*np.arange(2048)/2048))).real/2048
        return (a[0]+2*np.cos(t[:,None]*k)@(a[k]*np.sinc(k/g.B)**g.d))/np.sqrt(g.M)
    w=integral(64);assert max(abs(w-integral(128)))<1.e-13
    return w
def design(kind,param):
    g=Grid(6,2) if kind=='cyclic' else Grid(4,3)
    y=centers(g);t=2*pi*(y[:,-1]-y[:,:-1].sum(1))-(param if kind=='cyclic' else .65)
    c=np.cos(t);s=np.sin(t)
    k=(sum(1<<(j*g.bits) for j in range(g.d)) if kind=='cyclic' else sum(z<<(3*j) for j,z in enumerate((1,3,5,6))))
    chi=np.array([(-1)**((a&k).bit_count()) for a in range(g.M)])
    assert abs(chi@c)+abs(chi@s)<1.e-9
    if kind=='cyclic':
        amp=.85*np.sinc(1./g.B)**g.d;beta=0.
        p=(1+amp*c)/g.M;a=weights(g,param)
    else:
        amp=.45;beta=param
        p=(1+amp*c+beta*chi)/g.M;a=np.sqrt(p)
    assert abs(2*c@p-amp)<1.e-12 and abs(2*s@p)<1.e-12 and abs(chi@p-beta)<1.e-12
    for j in range(g.d):
        assert np.max(abs(p.reshape((g.B,)*g.d).sum(j)-g.B/g.M))<1.e-14
    return g,p,a,c,s,chi,amp,beta
def job(i):
    kind,param=TESTS[i]
    g,p,a,c,s,chi,A,B=design(kind,param)
    rows=[]
    for n in truth.SIZES:
        for j in range(48):
            seed=156230741+i*1000000+n+157*j
            if kind=='cyclic':
                X=truth.data('joint',g,n,seed);X[:,-1]=(X[:,-1]+param/(2*pi))%1.
            else:
                rng=np.random.default_rng(seed)
                labels=rng.choice(g.M,n,p=p)
                ids=((labels[:,None]>>(np.arange(g.d)*g.bits))&(g.B-1))
                X=(ids+rng.random((n,g.d)))/g.B
            f=est.learn(X,g.bits);C=f.C;x,u,v,z,w=C.info()
            res={'comm':float(np.linalg.norm(z-w))}
            sh=echo.protected_shifts(g,g.counts(X)/n,C.p,n)
            for key,q in [('coherent',f.law()),('gradient',C.p),('dephased',f.law('dephased')),('echo',echo.mix(C.p,sh)),('shrink',C.shrink(.3,.2))]:
                cc=2*c@q;ss=2*s@q;ww=chi@q
                res[key]=float(np.sqrt(max(0.,1-a@np.sqrt(q))))
                res[key+'_A']=float(cc);res[key+'_B']=float(ww);res[key+'_S']=float(ss)
                res[key+'_off']=float(g.M*q@q-1.-.5*(cc*cc+ss*ss)-ww**2)
                res[key+'_err']=float((cc-A)**2+ss**2+(ww-B)**2)
            rows.append(dict(case=kind+str(param),group=kind,param=param,n=n,seed=seed,A=A,B=B,res=res))
    return rows

def report(rows):
    for k in ('cyclic','mixed'):
        group=[r for r in rows if r['group']==k]
        print(k,len(group),'comm',sum(r['res']['comm']>1.e-10 for r in group))
        for key in ('coherent','gradient','dephased','echo','shrink'):
            print(key,'mean H, off-mode, correlation squared error, coherent-H minus this',np.mean([r['res'][key] for r in group]),np.mean([r['res'][key+'_off'] for r in group]),np.mean([r['res'][key+'_err'] for r in group]),sc.interval(group,'coherent',key))
        z=np.array([[r['res']['coherent_'+a]-r['res']['gradient_'+a] for a in ('A','S','B')] for r in group])
        print('max abs changes A,S,B',np.abs(z).max(0),'mean',z.mean(0))
        for n in truth.SIZES:
            for param in ([None] if k=='cyclic' else [0.,.04,.12,.3]):
                rd=[r for r in group if r['n']==n and (param is None or r['param']==param)]
                mean=lambda key:np.mean([r['res'][key] for r in rd])
                print(n,param,'truth A B',rd[0]['A'],rd[0]['B'],'mean A B grad, coherent, deph',np.round([mean(j+'_'+u) for j in ('gradient','coherent','dephased') for u in ('A','B')],7),'deltaH',np.round(sc.interval(rd,'coherent','gradient'),8))
if __name__=='__main__':sc.run(job,range(len(TESTS)),'signals.json',report)
