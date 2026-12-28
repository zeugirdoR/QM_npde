"""Single-address exact evolution and capped-bond MPS of an interacting dual-rail echo."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
from functools import lru_cache
from pathlib import Path
import json, math, sys, time
import numpy as np

def angles(m,bits,L,a):
    i=np.arange(L)[:,None]
    j=np.arange(m)[None,:]
    return a*2.**(-(j%bits))*(1+.25*np.cos((i+1)*(j+1)))*(-1.)**((i+j)%2)

def rot(t):
    c,s=math.cos(t),math.sin(t)
    return np.array([[c,-s],[s,c]])

@lru_cache(3)
def basis(m):
    x=np.arange(1<<m,dtype='uint32')
    weight=np.zeros(len(x),dtype=np.int16)
    z=np.ones((2,len(x)),dtype=np.int8)
    for j in range(m):
        weight+=((x>>j)&1).astype(np.int16)
        if j+1<m:z[j%2, ((x>>j)&3)==3]*=-1
    return z,weight

def dense_rot(psi,t):
    # Consecutive sites are combined into tiny Kronecker factors for the exact reference.
    for j in range(0,len(t),4):
        h=min(len(t)-j,4)
        g=rot(t[j])
        for u in range(1,h):g=np.kron(rot(t[j+u]),g)
        w=psi.reshape(-1,1<<h,1<<j)
        if j==0:psi=(w[...,0]@g.T).reshape(-1)
        else:psi=(g@w).reshape(-1)
    return psi

def launch(x,t):
    L,m=t.shape;z,_=basis(m)
    psi=np.zeros(1<<m);psi[x]=1.
    for l,r in enumerate(t):
        psi=dense_rot(psi,r)
        if l<L-1:psi*=z[l%2]
    return psi

def reverse(psi,t,tau):
    L,m=t.shape;z,w=basis(m)
    psi=psi*np.exp(-1j*tau*w)
    for l in range(L-1,-1,-1):
        if l<L-1:psi*=z[l%2]
        psi=dense_rot(psi,-t[l])
    return psi

def spectrum(psi,m):
    assert abs(np.linalg.norm(psi)-1.)<2.e-11
    sigma=np.linalg.svd(psi.reshape(1<<(m-m//2),-1),compute_uv=False)
    p=sigma**2;p/=p.sum()
    s=p[p>0.]
    return dict(rank999=int(np.searchsorted(np.cumsum(p),.999)+1),
                rank99=int(np.searchsorted(np.cumsum(p),.99)+1),
                entropy=float(-s@np.log2(s)),
                tail8=float(p[8:].sum()),tail16=float(p[16:].sum()))

class MPS:
    # Tensor j is site j, with bond axes before and after the physical index.
    # A single center moves across the chain, changing direction after each layer.
    def __init__(self,m,x,cap):
        self.A=[np.eye(2)[(x>>j)&1].reshape(1,2,1) for j in range(m)]
        self.cap=cap;self.left=True
        self.discarded=[]
    def single(self,j,g):
        t=self.A[j]
        self.A[j]=(g@t)
    def pair(self,j):
        if not self.left:
            a=self.A[j+1].transpose(2,1,0)
            b=self.A[j].transpose(2,1,0)
        else:a,b=self.A[j:j+2]
        h,k=a.shape[0],b.shape[2]
        t=a.reshape(2*h,-1)@b.reshape(-1,2*k)
        t[1::2,k:]*=-1.
        u,s,v=np.linalg.svd(t,full_matrices=False)
        rank=min(self.cap,max(1,np.count_nonzero(s>1.e-14)))
        tail=float(s[rank:]@s[rank:]);self.discarded.append(tail)
        aa=u[:,:rank].reshape(h,2,rank)
        bb=((s[:rank]/np.linalg.norm(s[:rank]))[:,None]*v[:rank]).reshape(rank,2,k)
        if not self.left:aa,bb=bb.transpose(2,1,0),aa.transpose(2,1,0)
        self.A[j],self.A[j+1]=aa,bb
    def shift(self,j):
        if self.left:a,b=self.A[j:j+2]
        else:a,b=self.A[j+1].transpose(2,1,0),self.A[j].transpose(2,1,0)
        h,k=a.shape[0],b.shape[2]
        q,r=np.linalg.qr(a.reshape(h*2,-1))
        aa=q.reshape(h,2,-1);bb=(r@b.reshape(b.shape[0],-1)).reshape(-1,2,k)
        if not self.left:aa,bb=bb.transpose(2,1,0),aa.transpose(2,1,0)
        self.A[j],self.A[j+1]=aa,bb
    def collisions(self,parity):
        m=len(self.A)
        for j in (range(m-1) if self.left else range(m-2,-1,-1)):
            if j%2==parity:self.pair(j)
            else:self.shift(j)
        self.left=not self.left
    def evolution(self,t,tau):
        L,m=t.shape
        for l in range(L):
            for j,z in enumerate(t[l]):self.single(j,rot(z))
            if l<L-1:self.collisions(l%2)
        for j in range(m):self.single(j,np.diag([1.,np.exp(-1j*tau)]))
        for l in range(L-1,-1,-1):
            if l<L-1:self.collisions(l%2)
            for j,z in enumerate(t[l]):self.single(j,rot(-z))
    def dense(self):
        y=np.ones((1,1))
        for a in reversed(self.A):
            d=a.shape[0];y=(y@a.transpose(1,0,2).reshape(d*2,-1).T).reshape(-1,d)
        y=y[:,0]
        assert abs(np.linalg.norm(y)-1.)<2.e-11
        return y

def scores(psi,ref):
    p=np.abs(psi);q=np.abs(ref)
    return dict(H=float(np.linalg.norm(p-q)/np.sqrt(2.)),TV=float(.5*np.abs(p*p-q*q).sum()),fidelity=float(abs(np.vdot(psi,ref))**2))

def mps_scores(x,t,tau,cap,ref):
    state=MPS(t.shape[1],x,cap);state.evolution(t,tau);y=state.dense()
    return dict(scores(y,ref),max_discarded=max(state.discarded,default=0.))

def sample_label(m,bits,seed):
    """Reproduce the first synthetic observation on the joint and chain validation grids."""
    if bits==1:return int(np.random.default_rng(seed).integers(1<<m)),'uniform label'
    d=m//bits
    rng=np.random.default_rng(seed);x=rng.random(d)
    if bits==3:
        rho=.8;u=x[1:]
    elif bits==2:
        rho=.85;u=x[-1:]
    lo=np.zeros_like(u);hi=np.ones_like(u)
    for _ in range(50):
        z=(lo+hi)/2;choose=z+rho*np.sin(2*np.pi*z)/(2*np.pi)<u
        lo=np.where(choose,z,lo);hi=np.where(choose,hi,z)
    if bits==3:x[1:]=(x[0]+np.cumsum((lo+hi)/2))%1
    else:x[-1]=(x[:-1].sum()+(lo[0]+hi[0])/2)%1
    return int((x*(1<<bits)).astype(int)@(1<<(bits*np.arange(d)))),('chain' if bits==3 else 'joint')

def run(m,bits,L,a,taus,seed=301911,cap=(8,16)):
    x,source=sample_label(m,bits,seed)
    t=angles(m,bits,L,a)
    psi=launch(x,t)
    before=spectrum(psi,m)
    rows=[]
    for tau in taus:
        ref=reverse(psi,t,tau)
        ret=float(abs(ref[x])**2)
        out=spectrum(ref,m)
        approx={str(q):mps_scores(x,t,tau,q,ref) for q in cap}
        rows.append(dict(m=m,bits=bits,L=L,a=a,tau=tau,seed=seed,x=x,source=source,
                         launch=before,output=out,return_probability=ret,approx=approx,
                         H_off=float(np.sqrt(max(0,1-np.sqrt(ret))))))
    return rows

def show(r):
    b=r['launch'];e=r['output'];h=r['approx']
    print('%2d %d %2d  %.3f %.3f %6d %4d %4d %6.3f %6.3f %.6f %.6f %.6f %.6f'%(r['m'],r['bits'],r['L'],r['a'],r['tau'],r['x'],b['rank999'],e['rank999'],b['entropy'],e['entropy'],h['8']['H'],h['16']['H'],r['H_off'],r['return_probability']),flush=True)

def check():
    rng=np.random.default_rng(662324)
    worst=0.
    for m in range(2,11):
        for L in [m-1,m,2*m]:
            x=int(rng.integers(1<<m))
            t=angles(m,1,L,float(rng.uniform(.15,1.55)))
            v=launch(x,t);z=reverse(v,t,0.)
            e=np.zeros_like(v);e[x]=1
            assert np.max(np.abs(e-z))<1.e-12
            tau=float(rng.uniform(-3.,3.))
            y=reverse(v,t,tau);w=MPS(m,x,1<<(m//2))
            w.evolution(t,tau);error=np.max(np.abs(y-w.dense()));worst=max(error,worst)
            assert error<1.e-11
    print('27 full-bond comparisons. Maximum absolute amplitude error',worst,flush=True)

def suite():
    rows=[]
    for m in [8,12,16,18,20]:
        for L in [m,2*m]:
            rows.extend(run(m,1,L,.55,[1.1,.12]))
    for m in [12,18]:
        rows.extend(run(m,1,m,.18,[.12]))
    for b in [2,3]:
        rows.extend(run(12,b,12,.55,[1.1,.12]))
    return rows

if __name__=='__main__':
    check()
    if '--check' in sys.argv:sys.exit()
    path=Path(__file__).resolve().with_name('mh_rank.json')
    if '--read' in sys.argv:rows=json.loads(path.read_text())
    else:
        rows=suite()
        if '--save' in sys.argv:path.write_text(json.dumps(rows,indent=1))
        else:
            for r,v in zip(rows,json.loads(path.read_text()),strict=True):
                for k in ['8','16']:
                    assert abs(r['approx'][k]['H']-v['approx'][k]['H'])<1e-7
    print('m b L a tau x R999_in R999_out entropy_in entropy_out H8 H16 H_off p_return')
    for r in rows:show(r)
