"""All settings chosen from the data by leave-one-out likelihood. Born: psi=exp(-u^2/2s), s=m e^{i t}; overlaps are real:
<psi_a,psi_b> = const*exp(-(a-b)^2/(4 m cos t)). HG = Hjort-Glad kernel estimator with a fitted-Gaussian start."""
import numpy as np, sys
seed=int(sys.argv[1]); n=int(sys.argv[2]); R=int(sys.argv[3]); r=np.random.default_rng(seed)
x=np.linspace(-9,9,601); dx=x[1]-x[0]
phi=lambda x,m=0,v=1: np.exp(-(x-m)**2/(2*v))/np.sqrt(2*np.pi*v)
def mix(w,m,v): 
    w,m,v=map(np.array,(w,m,v)); return (lambda n:(lambda k:r.normal(m[k],np.sqrt(v[k])))(r.choice(len(w),n,p=w)), sum(a*phi(x,b,c) for a,b,c in zip(w,m,v)))
laws={'gaussian':mix([1.],[0.],[1.]),'near: slight skew':mix([.8,.2],[-.2,.8],[.85,.85]),'near: slight heavy tail':mix([.8,.2],[0,0],[.8,1.8]),'far: two bumps':mix([.5,.5],[-1.5,1.5],[.36,.36])}
hs=np.geomspace(.12,1.0,12); hg=np.r_[np.geomspace(.2,1.5,9),3,8]; ms=np.geomspace(.08,1.6,12); ts=[0,.4,.8,1.1,1.3]
H=lambda p:1-np.sum(np.sqrt(np.maximum(p,0)*f))*dx; norm=lambda p:p/(p.sum()*dx); L=lambda a:np.log(np.maximum(a,1e-300)).sum()
def one(X):
    D=X[:,None]-X[None]; E=x[:,None]-X[None]; o={}
    def k(h): K=phi(D,0,h*h); return (K.sum(1)-K[0,0])/(n-1)
    h=max(hs,key=lambda h:L(k(h))); o['kernel average']=H(phi(E,0,h*h).mean(1))
    m,v=X.mean(),X.var(); o['fitted Gaussian']=H(phi(x,m,v)); g=phi(X,m,v)
    def hj(h):
        A=phi(E,0,h*h)/g; p=phi(x,m,v)*A.mean(1); Z=p.sum()*dx; K=phi(D,0,h*h)/g; return L(g*(K.sum(1)-np.diag(K))/(n-1)/Z),p/Z
    o['Gaussian-start kernel']=H(max((hj(h) for h in hg),key=lambda q:q[0])[1])
    def bl(mm,t):
        s=mm*np.exp(1j*t); a=np.exp(-D**2/(2*s)).sum(1)-1; G=np.exp(-D**2/(4*mm*np.cos(t))); q=G.sum(1); Z=(G.sum()-2*q+1)*np.sqrt(np.pi*mm/np.cos(t)); return L(np.abs(a)**2/Z)
    S={(mm,t):bl(mm,t) for mm in ms*v for t in ts}; be=lambda mm,t:H(norm(np.abs(np.exp(-E**2/(2*mm*np.exp(1j*t))).sum(1))**2))
    o['squared, real']=be(*max((q for q in S if q[1]==0),key=S.get)); b=max(S,key=S.get); o['squared, complex']=be(*b); return o
for name,(draw,f) in laws.items():
    T=[one(draw(n)) for _ in range(R)]; ks=list(T[0]); A=1e3*np.array([[t[k] for k in ks] for t in T]); se=A.std(0,ddof=1)/np.sqrt(R); d=A[:,4]-A[:,3]; e=A[:,4]-A[:,2]; q=A[:,4]-A[:,0]
    sd=lambda z:f'{z.mean():+.2f}±{z.std(ddof=1)/np.sqrt(R):.2f}'
    print(f'n={n} {name:24s}',' | '.join(f'{k} {a:.2f}±{b:.2f}' for k,a,b in zip(ks,A.mean(0),se)),f'|| complex minus real {sd(d)}, minus Gaussian-start {sd(e)}, minus kernel {sd(q)}',flush=True)
