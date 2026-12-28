"""Observation-fed open spin chain, with an explicit state-vector and an MPS implementation."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from time import perf_counter
from pathlib import Path
import json
from math import sqrt
from functools import lru_cache
phi=np.pi/4
Uread=np.array([[1,np.exp(-1j*phi)],[1,-np.exp(-1j*phi)]])/sqrt(2)
def one(ax,angle):
    c,s=np.cos(angle/2),np.sin(angle/2)
    if ax=='X':return np.array([[c,-1j*s],[-1j*s,c]])
    if ax=='Y':return np.array([[c,-s],[s,c]])
    return np.diag(np.exp(1j*angle*np.array([-.5,.5])))
@lru_cache(None)
def plan(K,gain):
    # Fixed independent control offsets, same for both observation laws.
    rng=np.random.default_rng(907730+K+int(os.getenv("DROPLET_CONTROL_OFFSET","0")))
    out=[]
    for t in range(K):
        a=rng.uniform(.75,1.62,K);b=rng.uniform(-.45,.45,K)
        h=rng.uniform(-1.9,1.9,K);w=rng.uniform(.45,1.16,K)
        J=rng.uniform(.46,.86,K-1)
        W=np.array([[one('Z',h[j])@one('X',a[j])@one('Y',b[j]+(2*bit-1)*w[j]) for j in range(K)] for bit in [0,1]])
        phase=np.exp(-1j*gain*J[:,None]*[1,-1,-1,1])
        # Reset strength is .85 on the left and .55 on the right.
        out.append((W,phase,.85 if t%2==0 else .55))
    return out

def reset_vector(bit,t):
    phase=(2*bit-1)*(.93 if t%2==0 else 1.38)
    return np.array([1.,np.exp(1j*phase)])/sqrt(2)

def tape(K,seed,p):
    u=np.random.default_rng(seed).random((K,3))
    return [(int(x<p),b,c) for x,b,c in u]

@lru_cache(None)
def dense_plan(K,gain):
    diag=np.arange(1<<K)
    result=[]
    for W,E,r in plan(K,gain):
        d=np.ones(1<<K,complex)
        for j,e in enumerate(E):d*=e[(diag>>(K-j-2))&3]
        packed=[]
        for row in W:
            blocks=[]
            for j in range(0,K,4):
                gate=np.ones((1,1),complex)
                for w in row[j:j+4]:gate=np.kron(gate,w)
                blocks.append(gate)
            packed.append(blocks)
        result.append((packed,d,r))
    return result

def vector(K,gain,tape):
    v=np.full(1<<K,2.**(-K/2),complex)
    for t,((bit,hit,u),(W,E,r)) in enumerate(zip(tape,dense_plan(K,gain))):
        if hit<r:
            x=v.reshape(2,-1) if t%2==0 else v.reshape(-1,2).T
            i=int(u>=np.vdot(x[0],x[0]).real)
            b=x[i]/np.linalg.norm(x[i]);a=reset_vector(bit,t)
            v=(np.outer(a,b) if t%2==0 else np.outer(b,a)).ravel()
        for w in W[bit]:v=(w@v.reshape(len(w),-1)).T.copy()
        v=v.ravel()*E
    assert abs(np.linalg.norm(v)-1)<1e-10
    return v

def scores(v,K):
    z=[]
    for j in range(K):
        a=v.reshape(1<<j,2,-1)
        z.append(2.*np.einsum('ij,ij->',a[:,0,:].conj(),a[:,1,:]))
    return np.asarray(z)
def ent(v,K):
    s=np.linalg.svd(v.reshape(1<<(K//2),-1),compute_uv=False)**2
    assert abs(sum(s)-1)<1e-10
    return float(-s@np.log2(s+1e-300)),float(s[:8].sum()),float(s[:16].sum())

def truncated(K,gain,tape,cap):
    A=[np.full((1,2,1),1/sqrt(2),complex) for _ in range(K)]
    for t,((bit,hit,u),(W,E,r)) in enumerate(zip(tape,plan(K,gain))):
        right=t%2==0
        if hit<r:
            j=0 if right else K-1
            x=A[j];i=int(u>=np.vdot(x[:,0,:],x[:,0,:]).real)
            b=x[:,i,:]/np.linalg.norm(x[:,i,:])
            A[j]=b[:,None,:]*reset_vector(bit,t)[None,:,None]
        A=[w@a for w,a in zip(W[bit],A)]
        for j in (range(K-1) if right else range(K-2,-1,-1)):
            L,R=A[j],A[j+1];l,h=L.shape[0],R.shape[2]
            B=L.reshape(l*2,-1)@R.reshape(-1,2*h)
            B.reshape(l,4,h)[:]*=E[j].reshape(1,4,1)
            U,s,V=np.linalg.svd(B,full_matrices=False)
            k=min(len(s),cap);s=s[:k]/np.linalg.norm(s[:k])
            if right:
                A[j]=U[:,:k].reshape(l,2,k)
                A[j+1]=(s[:,None]*V[:k]).reshape(k,2,h)
            else:
                A[j]=(U[:,:k]*s).reshape(l,2,k)
                A[j+1]=V[:k].reshape(k,2,h)
    assert K%2==0 # final center is on left
    L=np.ones((1,1),complex);z=[]
    for a in A:
        X,Y=a[:,0,:],a[:,1,:]
        z.append(2*np.trace(X.conj().T@L@Y))
        L=X.conj().T@L@X+Y.conj().T@L@Y
    assert abs(L[0,0]-1)<1e-10
    return np.array(z)
def measurements(z):
    # Center, boundary and all-site binary readouts. The real part is the measured equatorial quadrature.
    K=len(z)
    return np.array([z[K//2-1:K//2+1].mean(),z[-1],z.mean()])*np.exp(-1j*phi)
def check():
    err=0
    for K in (2,4,6,8,10):
        for gain in (0.25,1.):
            for seed in range(4):
                z=tape(K,491+seed,.5)
                v=vector(K,gain,z)
                err=max(err,max(abs(scores(v,K)-truncated(K,gain,z,1<<(K//2)))))
    assert err<1e-10
    print('maximum untruncated validation error',err,flush=True)
    return float(err)
if __name__=='__main__':check()
