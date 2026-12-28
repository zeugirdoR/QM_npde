"""Statistics and exact amplitude propagation of noncommuting correlation subspaces."""
from dataclasses import dataclass
import numpy as np
from scipy.fft import fftn,ifftn
from roots import Grid
import model,study as sc

def walsh(x):
    w=x.copy()
    step=1
    while step<w.shape[-1]:
        p=w.reshape(-1,2*step);v=p[:,:step].copy()
        p[:,:step]+=p[:,step:];p[:,step:]=v-p[:,step:]
        step*=2
    return w/np.sqrt(w.shape[-1])

def fourier(g,x,inverse=False):
    shape=x.shape[:-1]+(g.B,)*g.d
    return (ifftn if inverse else fftn)(x.reshape(shape),axes=tuple(range(-g.d,0)),norm='ortho').reshape(x.shape)

def partner(g):
    return sum((-((np.arange(g.M)>>(j*g.bits))&(g.B-1))%g.B)<<(j*g.bits) for j in range(g.d))

def source(g,X):
    s=np.sqrt(model.pilot(g,X)[1])
    folds=np.array_split(X,4)
    reps=np.stack([np.sqrt(model.pilot(g,np.concatenate(folds[:i]+folds[i+1:]))[1]) for i in range(4)])
    b=reps.mean(0);v=b/np.linalg.norm(b)
    grad=sc.tangent(g,s,v)
    return s,b,grad,reps

def diagnostics(y):
    E=abs(y[0])**2
    V=.75*np.sum(abs(y[1:]-y[1:].mean(0))**2,axis=0)
    return E,V

class Features:
    def __init__(self,g,data):
        self.g=g;self.pilot,self.b,self.p,self.jack=data
        self.s=np.sqrt(self.p);self.target=self.b/np.linalg.norm(self.b)
        roots=np.vstack((self.s,self.jack))
        self.w=diagnostics(walsh(roots))
        idx=partner(g)
        self.f=tuple(.5*(u+u[idx]) for u in diagnostics(fourier(g,roots)))
    def build(self,kappa):
        masks=[]
        for E,V in (self.w,self.f):
            hits=(E<=kappa*V)&(V>1.e-22)
            hits[0]=False;masks.append(hits)
        return Plan(self.g,self.p,*masks,self.target)

@dataclass
class Plan:
    g:Grid
    p:np.ndarray
    wp:np.ndarray
    fq:np.ndarray
    target:np.ndarray
    def __post_init__(self):
        self.s=np.sqrt(self.p)
    def P(self,x):return walsh(self.wp*walsh(x))
    def Q(self,x):
        z=fourier(self.g,self.fq*fourier(self.g,x),True)
        return z.real if np.isrealobj(x) else z
    def project(self,name,x):return self.P(x) if name=='P' else self.Q(x)
    def sign(self):
        k=self.P(self.Q(self.s))-self.Q(self.P(self.s))
        return 1. if (self.target-self.s)@k>=0 else -1.
    def loop(self,a,sgn=None):
        b=(self.sign() if sgn is None else sgn)*a
        return [('P',a),('Q',b),('P',-a),('Q',-b)]
    def wave(self,seq):
        u=self.s.astype(complex)
        for K,a in seq:u+=np.expm1(1j*a)*self.project(K,u)
        return u
    def evolve(self,seq,tilt=0.,dephase=()):
        # y[environment,marker,address]; retain every environment value
        y=np.zeros((1,2,self.g.M),complex);y[0,0]=self.s
        for t,(K,a) in enumerate(seq,1):
            h=tilt if K=='Q' else 0.
            A=np.cos(a)-1.;B=np.sin(a)*np.cos(h);C=1j*np.sin(a)*np.sin(h)
            z=self.project(K,y)
            y[:,0]+=(A-C)*z[:,0]-B*z[:,1]
            y[:,1]+=B*z[:,0]+(A+C)*z[:,1]
            if t in dephase:
                v=y;y=np.zeros((2*len(v),2,self.g.M),complex)
                y[:len(v),0]=v[:,0];y[len(v):,1]=v[:,1]
        return y
    def law(self,seq,tilt=0.,dephase=()):
        if tilt==0. and not dephase:
            return abs(self.wave(seq))**2
        return np.sum(abs(self.evolve(seq,tilt,dephase))**2,axis=(0,1))
    def paths(self,seq):
        # Branches of a dephased Y-marker chain, in time-bit order.
        u=self.s[None,:];weights=np.ones(1)
        for k,a in seq:
            u=np.vstack((u,u-2*self.project(k,u)))
            w=np.sin(a/2)**2
            weights=np.r_[(1-w)*weights,w*weights]
        return u*u,weights
    def info(self):
        x=self.s;u=self.P(x);v=self.Q(x)
        return x,u,v,self.Q(u),self.P(v)
    def shrink(self,a,b):
        y=self.s-a*self.P(self.s)
        y-=b*self.Q(y)
        return y*y/(y@y)

def pairs(info,reverse=False):
    x,u,v,z,w=info
    if reverse:u,v,z=v,u,w
    return np.stack([x*x,(x-2*u)**2,(x-2*v)**2,(x-2*u-2*v+4*z)**2,2*(u*v-x*z)])
def coeff(a,b,deph=False):
    i,j=np.sin(a/2)**2,np.sin(b/2)**2
    return [(1-i)*(1-j),i*(1-j),(1-i)*j,i*j,0 if deph else np.sin(a)*np.sin(b)]
def make(g,X,kappa):return Features(g,source(g,X)).build(kappa)
