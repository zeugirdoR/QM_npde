"""Exact marginals of the learned lexicographic circuit at high dimension."""
import numpy as np,channels as ch,classic,paths,check
from roots import Grid
from math import sqrt
from pathlib import Path
import time,json
def kernel_prefix(d,B,t,ops,k):
    if ops!=sorted(ops) or any(i>=j for i,j,a in ops):raise ValueError('One lexicographic sweep required')
    T=np.zeros((k,d))
    for i,j,a in ops:
        if i<k:T[i,j]+=a
    signs=1-2*((np.arange(1<<k)[:,None]>>np.arange(k))&1)
    z=signs@T
    a=np.prod((np.cos(z[:,:k])-signs*np.sin(z[:,:k]))/sqrt(2),axis=1)
    rho=np.outer(a,a)
    for j in range(k,d):rho*=np.cos(z[:,j,None]-z[None,:,j])
    U=ch.local(B,t)@np.array([[1,1],[1j,-1j]])/sqrt(2)
    L=U
    for j in range(1,k):L=np.kron(U,L)
    ker=np.einsum('ij,ij->i',L@rho,L.conj()).real
    assert abs(ker.sum()-1)<1.e-10 and ker.min()>-1.e-12
    return ker.clip(min=0).reshape((B,)*k)
def validate():
    rng=np.random.default_rng(4253);err=[]
    for d in range(3,8):
        g=Grid(d,2)
        ops=[(i,j,rng.uniform(-1.3,1.3)) for i in range(d) for j in range(i+1,d)]
        t=.25;K=ch.kernel(g,t,ops)
        for k in range(1,min(d,5)+1):
            p=kernel_prefix(d,4,t,ops,k)
            err.append(float(abs(p-K.reshape(-1,4**k).sum(0).reshape(p.shape)).max()))
    print('prefix tests',len(err),max(err))
    assert max(err)<1.e-12
def run():
    validate();res=[];B=4;k=7;g=Grid(k,2)
    S=check.lab(g)
    for d in (16,32,48):
        for label in ('uniform','chain'):
            rng=np.random.default_rng(130241+d);N=1024
            x=rng.integers(4,size=(N,d))
            if label=='chain':x[:,1:]=(x[:,:1]+np.cumsum(rng.choice(4,size=(N,d-1),p=[.45,.25,.05,.25]),axis=1))%4
            times=[]
            for rep in range(3):
                start=time.perf_counter()
                t,ops=paths.sparse_fit(x,4)
                step=time.perf_counter()
                f=classic.fit((x+.5)/4,2)
                times.append([step-start,time.perf_counter()-step])
            states=kernel_prefix(d,4,t,ops,k)
            cnt=g.counts((x[:,:k]+.5)/4);q=ch.convolve(ch.empirical(g,cnt),np.fft.fftn(states))
            D=np.array([.45,.25,.05,.25]) if label=='chain' else np.full(4,.25)
            p=np.prod(D[np.diff(S,axis=1)%4],axis=1)/4
            Q=D[(np.arange(4)[None,:]-np.arange(4)[:,None])%4]
            if label=='chain':
                assert len(f.factors)==d and all(i==j-1 for i,j,_ in f.factors)
                root=np.sqrt(f.factors[0][2]/16)
                for u,v,r in f.factors[1:]:root=root@np.sqrt(Q*r/4)
                H=sqrt(max(0.,1.-root.sum()))
            else:
                if not f.factors:H=0.
                else:
                    messages=np.ones((d,4));aff=1.
                    for i,j,r in reversed(f.factors):
                        z=np.sqrt(r/16)@messages[j]
                        if i==-1:aff*=z
                        else:messages[i]*=z
                    H=sqrt(max(0.,1.-aff))
            item=dict(law=label,d=d,k=k,H_lower=check.h(q,p),forest_full=H,fit_seconds=np.median(times,axis=0).tolist())
            print(item,flush=True);res.append(item)
    Path('prefix.json').write_text(json.dumps(res,indent=1))
if __name__=='__main__':run()
