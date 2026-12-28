"""Two interacting, independently prepared square-root distributions.
U contains row directions. Only the simulator evaluates joint projections.
"""
from dataclasses import dataclass
from functools import cached_property
import numpy as np
import signed as s, study
from roots import Grid

def normalize(p):
    if not np.all(np.isfinite(p)) or np.min(p)<-1e-10 or np.max(abs(p.sum(-1)-1.))>2e-9:
        raise FloatingPointError('Invalid marginal')
    p=np.maximum(0.,p)
    return p/p.sum(-1,keepdims=True)

@dataclass
class Axis:
    r:np.ndarray
    U:np.ndarray
    J:np.ndarray
    m:int
    @cached_property
    def gram(self):return self.U@self.U.T
    def weights(self,ridge):return self.J/(self.J+np.asarray(ridge)[...,None]/self.m)

def axis(v,x):
    q,D=s.geometry(v.f,x);r=np.sqrt(q)
    V=np.divide(D,r,out=np.zeros_like(D),where=r>0)
    V-=(V@r)[:,None]*r
    J=np.einsum('ed,ed->e',V,V);mask=J>1e-22
    return Axis(r,V[mask]/np.sqrt(J[mask])[:,None],J[mask],v.m)
def target(v,k):return np.sqrt((v.emp,v.smooth)[int(k)])
def program(v,cfg):
    # A-only controls. The second root is used only by a separate state loader.
    x,k,ridge,t,gamma,L=cfg
    a=axis(v,x)
    angles=t*a.weights(ridge)/L
    seq=[(u,z,gamma*z) for u,z in zip(a.U,angles) if z!=0.]*int(L)
    return a.r,target(v,k),seq

def run(a,B,params,details=False):
    """B can be a batch of roots. params rows are ridge, time, pair ratio, sweeps."""
    ridge,t,gamma,steps=np.atleast_2d(np.array(params,float)).T
    n=len(t);U=a.U;r=a.r;E=len(U)
    B=np.broadcast_to(B,(n,len(r)))
    G=a.gram;G2=G*G
    h=B@r;z=h.copy();V=B@U.T;W=np.zeros_like(V)
    lv=np.zeros_like(V);lw=np.zeros_like(V);c=np.zeros_like(V);Z=np.zeros_like(V)
    theta=(t/steps)[:,None]*a.weights(ridge)
    phi=theta*gamma[:,None]
    co,si,co2,si2=np.cos(theta),np.sin(theta),np.cos(phi),np.sin(phi)
    for l in range(int(max(steps))):
        for e in range(E):
            p=V[:,e];q=W[:,e];y=Z[:,e];on=(steps>l)
            dp=((co[:,e]-1.)*p-si[:,e]*q)*on;dq=(si[:,e]*p+(co[:,e]-1.)*q)*on
            dc=(si2[:,e]*z+(co2[:,e]-1.)*y)*on
            z+=((co2[:,e]-1.)*z-si2[:,e]*y)*on
            lv[:,e]+=dp;lw[:,e]+=dq;c[:,e]+=dc
            V+=dp[:,None]*G[e];W+=dq[:,None]*G[e];Z+=dc[:,None]*G2[e]
    v=B-h[:,None]*r+lv@U;w=lw@U
    diag=np.zeros_like(v)
    ix=np.flatnonzero((gamma!=0)&(t!=0))
    if len(ix) and E:
        if len(ix)>12 and E<=85:
            i,j=np.triu_indices(E)
            factors=c[ix][:,i]*c[ix][:,j]*((1.+(i!=j))*G[i,j])
            for start in range(0,len(r),512):
                sl=slice(start,start+512)
                diag[ix,sl]=factors@(U[i,sl]*U[j,sl])
        else:
            for row in ix:
                A=c[row,:,None]*U
                diag[row]=np.einsum('ed,ed->d',A,G@A)
    base=(z*z+np.einsum('nd,nd->n',v,v))[:,None]*r**2+w**2+diag
    signed=2*r*(z[:,None]*w+(c*V)@U)
    if details:return z,v,w,c,normalize(base+signed),normalize(base),normalize(base-signed)
    return normalize(base+signed),normalize(base)
def classical(a,B,ridge,time):
    # Spherical retraction. Only the independently tuned times are free here.
    r=a.r;U=a.U
    m=(a.weights(ridge)*(B@U.T))@U
    q=(r+np.asarray(time)[...,None]*m)**2
    return q/q.sum(-1,keepdims=True)
def spectral(a,b,ridge,t):
    """Simultaneous exchange. t is a fraction of pi/||K||, in [0,1]."""
    r=a.r;U=a.U;h=r@b;w=np.sqrt(a.weights(ridge))
    if not len(U):return r*r,0.,0.
    ev,O=np.linalg.eigh(w[:,None]*a.gram*w)
    phase=np.pi*t*ev/ev[-1]
    # sin(omega*e)/e is well defined even for rank-deficient bases.
    f=np.sinc(phase/np.pi)*(np.pi*t/ev[-1])
    s=(w*(O@(f*(O.T@(w*(U@b))))))@U
    x=s@b;y=s@s
    q=normalize((h*r+s)**2+max(0.,1.-h*h-y)*r*r)
    assert 0<=t<=1 and y<=x+1e-10 and (np.sqrt(q)@b)**2+1e-10>=h*h*(1+2*x-y)+x*x
    return q,x,y

def predict(v,cfg,kind='net'):
    x,k,ridge,t,gamma,L=cfg
    a=axis(v,x);b=target(v,k)
    if kind=='root':return classical(a,b,ridge,t)
    if kind=='spectral':return spectral(a,b,ridge,t)[0]
    return run(a,b,cfg[2:])[int(kind=='deph')][0]
def fit(X,bits,kind='net',cfg=None):
    X=np.asarray(X,float)
    if X.ndim!=2 or X.shape[1]<2 or len(X)<32 or not np.all((0<=X)&(X<1)) or bits<1:raise ValueError('Use at least 32 rows in the unit cube')
    g=Grid(X.shape[1],bits)
    if cfg is None:cfg=study.read('tp_policy.json')['0'][kind]
    return g,np.mean([predict(v,cfg,kind) for v in s.split(g,X)],axis=0)

def step_pinching(a,b,ridge,t,L):
    """Every exchange sign randomized independently. Equivalent to pinching A after every pulse."""
    r=a.r;U=a.U;T=np.vstack([b-(b@r)*r,U]);G=T@T.T
    A=np.zeros_like(G);A[0,0]=1.
    B=np.zeros_like(G);theta=t*a.weights(ridge)/L
    for layer in range(int(L)):
        for i,ang in enumerate(theta,1):
            g=G[i];p=A@g;q=B@g
            c=np.cos(ang)-1.;s2=np.sin(ang)**2
            A[i,:]+=c*p;A[:,i]+=c*p;A[i,i]+=c*c*(p@g)+s2*(q@g)
            B[i,:]+=c*q;B[:,i]+=c*q;B[i,i]+=c*c*(q@g)+s2*(p@g)
    d=np.einsum('ij,ij->j',T,B@T)
    return normalize((1.-d.sum())*r*r+d)
