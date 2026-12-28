"""Exact charge sampler of the full X,Y output on the signed hub-leaf graph.
Uses only numpy. All returned words use little-endian order, hub first per group.
"""
from pathlib import Path
import json,sys,time,itertools,math
import numpy as np

def _poly(old,v0,v1):
    z=np.zeros((*old.shape[:-1],old.shape[-1]+1),complex)
    z[...,:-1]=old*v0[...,None]
    z[...,1:]+=old*v1[...,None]
    return z

def _outer(v):
    return np.multiply.outer(v,v.conj())

class Graph:
    """Product Ry writes, phases, Y hubs and X leaves on m groups of k sites."""
    def __init__(self,theta,k,phi,eta,mask=0):
        self.t=np.asarray(theta,float).reshape(-1,k)
        self.k=k
        self.m=m=len(self.t)
        if k<2 or m<1:raise ValueError('Positive group count and k>=2 required')
        self.phi,self.eta=phi,eta
        self.sigma=np.array([1-2*((mask>>r)&1) for r in range(k-1)])
        self.n=((m+1)//2,m//2)
        self.sgn=1-2*(np.arange(1,k)%2)
        self.c=np.cos(.5*self.t)
        self.s=np.sin(.5*self.t)
        self.T=[v.ravel() for v in np.indices(tuple(1+n for n in self.n))]
        self.g=[np.arange(-self.n[1],self.n[0]+1),np.arange(-m,1)]
        self.maps=[self.T[0]-self.T[1]+self.n[1],m-self.T[0]-self.T[1]]

    def phases(self,c,g,h):
        return self.sigma*(self.eta*self.sgn*(g-(1-2*c)*h)+self.phi*h)

    def leaves(self,rng):
        # Unobserved hubs can be traced in Z for this marginal alone.
        h=(rng.random(self.m)<self.s[:,0]**2).astype(int)
        salt=np.array([h[::2].sum()-h[1::2].sum(),-h.sum()])
        g=salt[np.arange(self.m)%2,None]
        f=self.phases(np.arange(self.m)[:,None]%2,g,h[:,None])
        return (rng.random(f.shape)<.5*(1-np.sin(self.t[:,1:])*np.cos(f))).astype(int)

    def conditioned(self,leaves):
        """Return conditional hub sampler and scale relating its norm to leaf probability."""
        signs=1-2*np.asarray(leaves,int).reshape(self.m,self.k-1)
        V=[];logscale=0.
        for a in range(self.m):
            c=a%2
            v=np.stack((np.full(self.m+1,self.c[a,0],complex),np.full(self.m+1,self.s[a,0],complex)))
            # Scale per leaf by a common value for all G and h to avoid underflow.
            for j in range(1,self.k):
                f=self.eta*self.sgn[j-1]*(self.g[c][None,:]-(1-2*c)*np.arange(2)[:,None])+self.phi*np.arange(2)[:,None]
                f=(self.c[a,j]+signs[a,j-1]*self.s[a,j]*np.exp(1j*self.sigma[j-1]*f))/math.sqrt(2)
                scale=np.max(abs(f))
                if scale==0:raise ValueError('Impossible leaf event')
                v*=f/scale
                logscale+=2*np.log(scale)
            V.append(v)
        return _Hub(self,V),logscale

    def draw(self,rng):
        z=self.leaves(rng)
        h,_=self.conditioned(z)
        bits=h.draw(rng)
        return np.column_stack((bits,z)).ravel()

class _Hub:
    def __init__(self,graph,V):
        self.d=graph
        self.V=V
        R=graph.m+1
        self.start=[np.ones((R,1),complex) for c in range(2)]
        self.suf=[]
        for c in [0,1]:
            arr=[np.ones((R,R,1),complex)]
            for u,v in reversed(V[c::2]):
                arr.append(_poly(arr[-1],_outer(u),_outer(v)))
            self.suf.append(arr[::-1])

    def prefix(self,a,old,y):
        u,v=self.V[a]
        return _poly(old,u/math.sqrt(2),v*((2*y-1)*1j/math.sqrt(2)))

    def kernel(self,c,p):
        # [T,T'] matrix, after summing the suffix Hamming weight in class c.
        ix=self.d.maps[c]
        tail=self.suf[c][p.shape[-1]-1]
        offset=self.d.T[c][:,None]-np.arange(tail.shape[-1])
        front=np.where((offset>=0)&(offset<p.shape[-1]),p[ix[:,None],np.clip(offset,0,p.shape[-1]-1)],0)
        out=np.zeros((len(ix),len(ix)),complex)
        for i in range(tail.shape[-1]):
            out+=_outer(front[:,i])*tail[ix[:,None],ix[None,:],i]
        return out

    def weight(self,path):
        p=self.start.copy()
        for j,y in enumerate(path):p[j%2]=self.prefix(j,p[j%2],y)
        return float((self.kernel(0,p[0])*self.kernel(1,p[1])).sum().real)

    def draw(self,rng):
        d=self.d
        p=self.start.copy();components=[self.kernel(c,p[c]) for c in range(2)]
        path=[]
        for a in range(d.m):
            c=a%2
            cand=[self.prefix(a,p[c],y) for y in (0,1)]
            pair=[self.kernel(c,t) for t in cand]
            q=np.array([(t*components[1-c]).sum().real for t in pair])
            if q.sum()<=0 or q.min() < -1e-9*q.sum():raise ArithmeticError('Rescale or use higher precision')
            y=int(rng.random()*q.sum()>=q[0])
            p[c]=cand[y];components[c]=pair[y];path.append(y)
        return np.array(path,int)

def _generic_law(theta,k,W,rng=None,leaves=None):
    # Arbitrary hub/leaf phases W with shape (m,m*(k-1)).
    t=np.asarray(theta).reshape(-1,k)
    m=len(t)
    a=t[:,0]
    b=t[:,1:].ravel()
    if leaves is None:
        latent=(rng.random(m)<np.sin(a/2)**2).astype(int)
        p=.5*(1-np.sin(b)*np.cos(latent@W))
        leaves=(rng.random(len(b))<p).astype(int)
    bits=(np.arange(1<<m)[:,None]>>np.arange(m))&1
    angles=bits@W
    factors=(np.cos(b/2)+(1-2*leaves)*np.sin(b/2)*np.exp(1j*angles))/math.sqrt(2)
    amp=np.prod(np.where(bits,-1j*np.sin(a/2),np.cos(a/2)),axis=1)
    amp*=np.prod(factors,axis=1)
    for j in range(m):
        z=amp.reshape(-1,2,1<<j)
        u=z[:,0].copy();v=z[:,1].copy()
        z[:,0]=(u+v)/math.sqrt(2)
        z[:,1]=(u-v)/math.sqrt(2)
    return leaves,abs(amp)**2

def generic_draw(theta,k,W,rng):
    """Full joint X,Y sample for arbitrary real edge phases, exponential in hub count."""
    z,p=_generic_law(theta,k,W,rng)
    x=rng.choice(len(p),p=p/p.sum())
    h=(x>>np.arange(np.size(theta)//k))&1
    return np.column_stack((h,z.reshape(len(h),k-1))).ravel()

def arbitrary_checks():
    rng=np.random.default_rng(872)
    out=[]
    for k,m in [(3,3),(3,4),(4,4),(2,8)]:
        t=rng.uniform(-2.8,2.8,k*m)
        W=.82*rng.choice([-1.,1.],(m,(k-1)*m))
        for a in range(m):W[a,a*(k-1):(a+1)*(k-1)]=0.
        P,bits=dense(Graph(t,k,0.,0.),W)
        e=0.
        for _ in range(20):
            z=generic_draw(t,k,W,rng).reshape(m,k)
            l=z[:,1:].ravel()
            _,p=_generic_law(t,k,W,leaves=l)
            mask=(bits[:,:,1:]==z[:,1:]).all(axis=(1,2))
            e=max(e,float(np.max(abs(P[mask]-p))))
        assert e<1e-12
        out.append(dict(m=m,k=k,tested_words=20*(1<<m),max_abs_error=e))
    return out

def dense(g,W=None):
    n=g.m*g.k
    z=np.arange(1<<n)
    bits=((z[:,None]>>np.arange(n))&1).reshape(-1,g.m,g.k)
    amp=np.prod(np.where(bits,g.s,g.c),axis=(1,2)).astype(complex)
    phase=np.zeros_like(amp.real)
    for a,b in itertools.product(range(g.m),repeat=2):
        for r in range(1,g.k):
            phi=g.phi if a==b else g.eta*(-1)**(a+b+r+a*b)
            phi*=g.sigma[r-1]
            if W is not None:phi=W[a,b*(g.k-1)+r-1]
            phase+=phi*bits[:,a,0]*bits[:,b,r]
    amp*=np.exp(1j*phase)
    for i in range(n):
        B=amp.reshape(-1,2,1<<i)
        t=B[:,0].copy()
        u=B[:,1]*(1. if i%g.k else -1j)
        B[:,0]=(t+u)/math.sqrt(2);B[:,1]=(t-u)/math.sqrt(2)
    return abs(amp)**2,bits

def checks():
    rng=np.random.default_rng(6751)
    out=[];worst=0.
    for m,k in [(1,4),(2,3),(3,3),(4,2),(3,4),(4,4),(6,3)]:
        g=Graph(rng.uniform(-2.8,2.8,m*k),k,.91 if k*m<10 else 0.,-.64)
        P,bits=dense(g);w=k*m
        ids=range(1<<w) if w<=9 else rng.choice(1<<w,size=20,p=P/P.sum())
        e=0.;cache={}
        for ix in ids:
            y=bits[ix,:,0]
            leaves=bits[ix,:,1:]
            tag=leaves.tobytes()
            if tag not in cache:
                h,logscale=g.conditioned(leaves)
                scale=np.exp(logscale)
                cache[tag]=(h,scale)
                sel=(bits[:,:,1:]==leaves).all(axis=(1,2))
                for t in range(m+1):
                    prob=P[sel&(bits[:,:t,0]==y[:t]).all(axis=1)].sum()
                    e=max(e,abs(h.weight(y[:t])*scale-prob))
                h.draw(rng)
            h,scale=cache[tag]
            e=max(e,abs(h.weight(y)*scale-P[ix]))
        out.append(dict(m=m,k=k,width=w,words=len(ids),leaf_patterns=len(cache),max_abs_error=e))
        worst=max(worst,e)
    assert worst<3.e-13
    return out

def bench():
    rng=np.random.default_rng(172143)
    out=[]
    for m,k in [(3,4),(8,4),(12,4),(16,4),(24,4),(4,32),(4,128)]:
        g=Graph(rng.uniform(-2.8,2.8,m*k),k,.91 if k*m<10 else 0.,-.64)
        g.draw(rng)
        samples=[]
        for i in range(3):
            t=time.perf_counter()
            y=g.draw(rng)
            samples.append(1.e3*(time.perf_counter()-t))
        out.append(dict(m=m,k=k,width=m*k,median_ms=float(np.median(samples)),draw_ones=int(y.sum())))
    return out

if __name__=='__main__':
    path=Path(__file__).with_suffix('.json')
    if '--read' in sys.argv:report=json.loads(path.read_text())
    else:
        report={'checks':checks(),'arbitrary':arbitrary_checks()}
        if '--checks' not in sys.argv:report['bench']=bench()
        if '--save' in sys.argv:path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
