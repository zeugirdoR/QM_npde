"""Two interacting one-particle species. Exact spatial reduction, no postselection."""
import numpy as np
from scipy.fft import fftn,ifftn
from math import sqrt,log,pi,atan2,cos,sin
from roots import validation_loss

def spectral(g,n,tau=.5):
    v=np.sqrt(n/n.sum())
    c=fftn(v.reshape((g.B,)*g.d),norm='ortho')
    keep=abs(c)**2>=tau*tau*log(g.M)/n.sum()
    keep.flat[0]=True
    l=ifftn(c*keep,norm='ortho')
    assert np.max(abs(l.imag))<1.e-10
    return v,l.real.ravel(),keep.ravel()

def apply(v,l,M,mult=None,theta=pi/4,frac=1.,beta=None,return_state=False):
    # mult represents groups of identical coordinates. All calculations are in position space.
    def sumx(x):return x.sum() if mult is None else x@mult
    def dc(x):return x-sumx(x)/M
    u=np.ones_like(v)/sqrt(M)
    h=v-l;c0=sumx(v)/sqrt(M)
    mu=cos(theta)+sin(theta);nu=cos(theta)-sin(theta)
    A=dc(c0*(l+nu*h));B=dc(c0*(l+mu*h))
    diag=l*l+h*h+(mu+nu)*l*h
    t=1/sqrt(M-2)
    R=t*(sqrt(M)*dc(diag)-A-B)
    a=sumx(B*B);r=sumx(R*R);b=sumx(B*R)
    if beta is None:beta=frac*.5*atan2(2*b,a-r) if b or a!=r else 0.
    dB=(cos(beta)-1)*B+sin(beta)*R
    dR=(cos(beta)-1)*R-sin(beta)*B
    # position amplitude Y = J K^T + diag(diagB), rank <=4 plus a diagonal.
    J=np.stack((l,h,u,-t*dR),axis=1)
    K=np.stack((l+mu*h,nu*l+h,dB-t*dR,u),axis=1)
    diagB=sqrt(M)*t*dR
    if return_state:
        assert mult is None
        return J@K.T+np.diag(diagB)
    gram=K.T@K if mult is None else K.T@(K*mult[:,None])
    q=((J@gram)*J).sum(axis=1)+2*diagB*(J*K).sum(axis=1)+diagB**2
    assert q.min()>-1.e-10 and abs(sumx(q)-1.)<1.e-9
    q=q.clip(min=0);q/=sumx(q)
    info=dict(beta=float(beta),weak=float(sumx(h*h)),scatter=float(sumx(dR*dR+dB*dB)),
              dc_gain=float(sumx((B+dB)**2)-a),theta=theta)
    return q,info

def fit_n(g,n,tau=.5,**kw):
    v,l,mask=spectral(g,n,tau)
    q,meta=apply(v,l,g.M,**kw)
    meta.update(keep=int(mask.sum()),tau=tau)
    return q,meta

TAU=(.25,.375,.5,.75,1.)
def tuned(g,X):
    tr,va,n=g.split(X);best=None
    for tau in TAU:
        v,l,_=spectral(g,tr,tau)
        for frac in (1.,.5,0.):
            q,_=apply(v,l,g.M,frac=frac)
            score=validation_loss(q,va)
            if best is None or score<best[0]:best=(score,tau,frac)
    _,tau,frac=best
    q,meta=fit_n(g,n,tau,frac=frac)
    meta['frac']=frac
    return q,meta

def sparse(g,counts,tau=.5,**kw):
    # counts for occupied cells only, in any order. Last entry returns mass PER unseen cell.
    counts=np.asarray(counts)
    if (counts<=0).any() or not counts.size:raise ValueError('Supply positive occupied counts')
    N=counts.sum();S=counts.size;M=g.M
    if S/M>=tau*tau*log(M)/N or S>=M:raise ValueError('Sparse certificate not satisfied')
    v=np.r_[np.sqrt(counts/N),0.]
    l=np.full(S+1,v.sum()/M)
    return apply(v,l,M,mult=np.r_[np.ones(S),float(M-S)],**kw)

def sparse_depth(g,counts,layers,tau=.5):
    """All-depth exact contraction, when only DC is strong. Return S+1 per-cell probabilities."""
    counts=np.asarray(counts);S=counts.size;M=g.M;N=int(counts.sum())
    if not S or np.any(counts<=0) or S>=M or S/M>=tau*tau*log(M)/N:
        raise ValueError('Require positive occupied counts satisfying sparse certificate')
    mult=np.r_[np.ones(S),float(M-S)]
    v=np.r_[np.sqrt(counts/N),0.];u=np.full_like(v,1/sqrt(M))
    c0=v.sum()/sqrt(M);a=c0**2
    A0=c0*(v-c0*u)
    t=1/sqrt(M-2)
    R0=t*(sqrt(M)*(v**2-1/M)-2*A0)
    rot=np.eye(3)
    for op,x in layers:
        c,s=cos(x),sin(x)
        if op=='E':G=[[c,-s,0],[s,c,0],[0,0,1]]
        elif op=='S':G=[[1,0,0],[0,c,s],[0,-s,c]]
        else:raise KeyError(op)
        rot=G@rot
    dA,dB,dR=(rot-np.eye(3))@np.stack((A0,A0,R0))
    J=np.stack((v,dA-t*dR,u),axis=1);K=np.stack((v,u,dB-t*dR),axis=1)
    d=sqrt(M)*t*dR
    q=((J@(K.T@(K*mult[:,None])))*J).sum(axis=1)+2*d*(J*K).sum(axis=1)+d*d
    w=2*a*(1-a)+R0**2@mult
    assert q.min()>-1.e-10 and abs(q@mult-1)<1.e-9
    assert q[-1]*(M-S)<=4*w+1.e-9
    return q,w
