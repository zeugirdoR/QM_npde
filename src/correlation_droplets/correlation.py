"""Three-arm Walsh correlations, memory revisits, and exact contraction. No test labels."""
import numpy as np
from math import sqrt
from roots import fwht
from sectors import pilots,EPS
P=.25

def W(x):
    """Orthonormal Walsh on the last axis."""
    if x.ndim==1:return fwht(x)/sqrt(x.size)
    y=x.copy()
    D=y.shape[-1]
    j=1
    while j<D:
        a=y.reshape(-1,2*j)
        u=a[:,:j].copy()
        a[:,:j]+=a[:,j:];a[:,j:]=u-a[:,j:];j*=2
    y/=sqrt(D)
    return y

def offset(l,p=P):
    h=np.ones(1)
    for i in range(l):h=np.concatenate((sqrt(1-p)*h,sqrt(p)*h))
    return h

def edges(m,l):
    """Two sweeps. Distinct shifts per bit for m=2*l, m>=6."""
    assert m>=4 and 1<=l<=m
    for i in range(l):yield i,1<<((i+2)%m)
    for i in reversed(range(l)):yield i,1<<((i+2+m//2)%m if m>=6 else (i+3)%m)

class Plan:
    def __init__(self,s,b,l=None,p=P):
        self.s=s;self.b=b/np.linalg.norm(b);self.p=p
        D=self.D=s.size;m=self.m=D.bit_length()-1
        assert D==1<<m and abs(np.linalg.norm(s)-1)<1.e-10
        self.l=m//2 if l is None else l
        self.c=c=W(s);self.h=offset(self.l,p)
        z=W((1-EPS)*s*self.b/np.sqrt((1-EPS)*s*s+EPS/D))
        k=np.arange(D);self.a=[]
        for i,delta in edges(m,self.l):
            j=k^delta
            g=sqrt(p*(1-p))*(c*z[j]-c[j]*z)
            metric=(1-p)*c*c+p*c[j]**2+EPS/D
            self.a.append((i,delta,g,metric))
    def specs(self,tau,mode='reuse'):
        layers=self.a
        if mode=='once':layers=layers[:self.l]
        if mode=='backwards':layers=layers[::-1]
        return [(i,d,np.clip((tau/len(layers))*g/M,-np.pi/4,np.pi/4)) for i,d,g,M in layers]
    def state(self,tau,mode='reuse',nspec=None):
        specs=self.specs(tau,mode)[:nspec]
        y=self.h[:,None]*self.c
        for i,d,t in specs:apply(y,i,d,t)
        return y
    def law(self,tau,mode='reuse',nspec=None):
        return read(self.state(tau,mode,nspec))
    def velocity(self,tau):
        # Derivative with respect to a common multiplier of the compiled angles at zero.
        v=np.zeros(self.D);k=np.arange(self.D)
        for i,d,t in self.specs(tau):
            j=k^d
            v+=(t[j]-t)*self.c[j]
        return sqrt(self.p*(1-self.p))*v
    def tangent(self,tau):
        u=self.c+self.velocity(tau);y=W(u)
        return y*y/(y@y)
    def linear(self):
        # Unclipped derivative at zero, O(Dm) real arithmetic.
        v=np.zeros(self.D);k=np.arange(self.D)
        for i,d,g,M in self.a:
            j=k^d;t=g/M
            v+=(t[j]-t)*self.c[j]
        return sqrt(self.p*(1-self.p))*v/len(self.a)
    def pure(self,tau):
        y=W(self.c+tau*self.linear());return y*y/(y@y)

def apply(y,i,d,t):
    """Rotate exactly, in place. y[r,k]."""
    D=y.shape[1];stride=1<<i
    a=y.reshape(-1,2,stride,D)
    # Block swap of the logical bit d for rows with offset i set.
    def flip():
        b=a[:,1].reshape(a.shape[0],stride,-1,2,d)
        tmp=b[:,:,:,0].copy()
        b[:,:,:,0]=b[:,:,:,1];b[:,:,:,1]=tmp
    flip()
    x=a[:,0]
    z=a[:,1];c=np.cos(t);s=np.sin(t)
    tmp=x*c-z*s
    z[:]=z*c+x*s;x[:]=tmp
    flip()

def read(y):
    a=W(y);q=np.einsum('rk,rk->k',a,a)
    assert abs(q.sum()-1.)<1.e-10
    return q

def coarse(s,levels=1):
    """Remove weakest accessible fine bit(s) identically on all three arms."""
    m=s.size.bit_length()-1
    k=np.arange(s.size);x=s.copy();mask=0
    for _ in range(levels):
        avail=[j for j in range(m//2+1,m) if not (mask>>j)&1]
        if not avail:raise ValueError('Too many hidden bits')
        j=min(avail,key=lambda j: np.linalg.norm(x-x[k^(1<<j)]))
        mask|=1<<j
        x+=x[k^(1<<j)];x/=np.linalg.norm(x)
    return x,mask

def local(y):
    D=y.shape[1];r=np.arange(len(y))[:,None];k=np.arange(D);p=y*y
    assert 2*len(y)<=D
    return np.stack([p.sum(0)]+[np.bincount((k^mask).ravel(),weights=p.ravel(),minlength=D)
                                for mask in (r,r<<1)])

def sym_law(P,tau):
    y=P.h[:,None]*P.c
    for i,d,t in P.specs(tau):
        j=np.arange(t.size)^d
        apply(y,i,d,(t-t[j])/2)
    return read(y)

def factor(P,tau):
    """Deterministic classical approximation retaining one logical vector."""
    u=P.c;k=np.arange(P.D);p=P.p
    for i,d,t in P.specs(tau):
        j=k^d;a=np.cos(t);b=np.sin(t)
        u=((1-p)*a+p*a[j])*u+sqrt(p*(1-p))*(b[j]-b)*u[j]
    v=W(u)
    return v*v/(v@v)
