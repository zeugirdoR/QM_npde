"""Simulate a fixed lexicographic sweep using a bond-two operator for each outgoing star.
Unnormalised truncations allow a deterministic final error certificate in exact arithmetic.
"""
from math import sqrt,cos,sin
from pathlib import Path
import numpy as np,json,time
import channels as ch,paths
def right(A,k):
    # Canonicalise all sites > k without discarding anything.
    for j in range(len(A)-1,k,-1):
        a,_,b=A[j].shape
        q,r=np.linalg.qr(A[j].reshape(a,2*b).T,mode='reduced')
        A[j]=q.T.reshape(-1,2,b)
        A[j-1]=A[j-1]@r.T

def apply_star(A,i,T):
    d=len(A)
    # Y has eigenvalues +-1. Each component conditionally rotates every later bit.
    xs=np.array([[0,1],[1,0]]);ys=np.array([[0,-1j],[1j,0]])
    a=A[i]
    A[i]=np.concatenate([np.einsum('uv,avb->aub',(.5*(np.eye(2)+s*ys)),a) for s in (1,-1)],axis=2)
    for j in range(i+1,d):
        x=A[j];l,_,r=x.shape;t=T[i,j]
        m=cos(t)*x;h=(-1j*sin(t))*x[:,::-1,:]
        if j==d-1:A[j]=np.concatenate([m+h,m-h],axis=0)
        else:
            a=np.zeros((2*l,2,2*r),complex)
            a[:l,:,:r]=m+h;a[l:,:,r:]=m-h;A[j]=a
def compress(A,i,cap):
    right(A,i);loss=0.
    for j in range(i,len(A)-1):
        l,_,r=A[j].shape
        u,s,v=np.linalg.svd(A[j].reshape(2*l,r),full_matrices=False)
        n=min(cap,len(s))
        loss+=s[n:]@s[n:]
        A[j]=u[:,:n].reshape(l,2,n)
        B=A[j+1]
        A[j+1]=((s[:n,None]*v[:n])@B.reshape(r,-1)).reshape(n,2,-1)
    right(A,i+1)
    return sqrt(loss)
def fit(d,ops,cap):
    T=np.zeros((d,d))
    if ops!=sorted(ops) or any(j<=i for i,j,_ in ops):raise ValueError('Use a single lexicographic sweep')
    for i,j,t in ops:T[i,j]+=t
    A=[np.array([1.+0j,0j]).reshape(1,2,1) for _ in range(d)];err=[]
    for i in range(d-1):
        apply_star(A,i,T)
        err.append(compress(A,i,cap))
    right(A,0)
    norm=np.linalg.norm(A[0]);A[0]/=norm
    assert abs(norm**2+sum(x*x for x in err)-1)<1.e-9
    return A,min(1.,sum(err)),err
def vector(A):
    ans=A[0]
    for a in A[1:]:ans=np.tensordot(ans,a,axes=([-1],[0]))
    return ans.reshape(-1,order='F')
def draw(A,t,B,count,seed=85):
    rng=np.random.default_rng(seed);out=np.zeros((count,len(A)),int)
    # At each step the unmeasured suffix is right-canonical.
    L=ch.local(B,t);env=np.ones((count,1),complex)
    for i,a in enumerate(A):
        l,_,r=a.shape
        temp=(env@a.reshape(l,2*r)).reshape(count,2,r)
        z=np.einsum('bi,cir->cbr',L,temp)
        p=np.sum(abs(z)**2,axis=2)
        assert np.max(abs(p.sum(1)-1))<1.e-9
        cum=np.cumsum(p,axis=1);cum[:,-1]=1.
        ix=(cum<=rng.random((count,1))).sum(1)
        env=z[np.arange(count),ix,:]/np.sqrt(p[np.arange(count),ix,None])
        out[:,i]=ix
    return out
def check():
    rng=np.random.default_rng(92781);errors=[]
    for d in range(3,13):
        ops=[(i,j,rng.uniform(-.6,.6)) for i in range(d) for j in range(i+1,d)]
        v=ch.coeff(d,ops)
        for k in (2,4,8,64):
            A,lim,err=fit(d,ops,k);w=vector(A)
            assert np.linalg.norm(w-v)<=sqrt(2)*sum(err)+1.e-11
            if k==64:errors.append(float(abs(w-v).max()))
    print('40 dense comparisons. Max untruncated amplitude error',max(errors))
def big():
    stats=[]
    for d in (16,32,48):
        for label in ('uniform','chain'):
            rng=np.random.default_rng(130241+d);N=1024
            x=rng.integers(4,size=(N,d))
            if label=='chain':x[:,1:]=(x[:,:1]+np.cumsum(rng.choice(4,size=(N,d-1),p=[.45,.25,.05,.25]),axis=1))%4
            t,ops=paths.sparse_fit(x,4)
            for cap in (4,16,32,64):
                start=time.perf_counter()
                A,lim,err=fit(d,ops,cap)
                elapsed=time.perf_counter()-start
                y=draw(A,t,4,64)
                y=(y+x[rng.integers(N,size=len(y))])%4
                s=dict(d=d,law=label,t=t,channels=len(ops),cap=cap,H_bound=lim,fit_s=elapsed,sample64_s=time.perf_counter()-start-elapsed)
                stats.append(s)
                print(d,label,cap,lim,elapsed,flush=True)
    Path('tensor.json').write_text(json.dumps(stats,indent=1))
if __name__=='__main__':check();big()
