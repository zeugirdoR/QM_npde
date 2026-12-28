"""Exact two-row propagation by disagreement components, plus a capped-bond comparison."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'): os.environ[k]='1'
from functools import lru_cache
from pathlib import Path
import json, math, sys
import numpy as np

def angles(m,bits,L,a,u=0.):
    ell=np.arange(L)[:,None];j=np.arange(m)[None,:]
    return a*2.**(-u*(j%bits))*(1.+.35*np.sin(ell*(j+1)))

def runs(m,x,xp):
    """Yield start, length, initial low-endian state, and the two frozen boundary bits."""
    diff=x^xp
    i=0
    while i<m:
        if (diff>>i)&1:
            j=i+1
            while j<m and (diff>>j)&1:j+=1
            yield i,j-i,(x>>i)&((1<<(j-i))-1), ((x>>(i-1))&1 if i else 0), ((x>>j)&1 if j<m else 0)
            i=j
        else:i+=1

@lru_cache(maxsize=8)
def cz_phase(m,left,right,phi=math.pi):
    i=np.arange(1<<m,dtype=np.uint64)
    flip=(i&1)*left+(i>>(m-1))*right
    for j in range(m-1):flip+=(((i>>j)&3)==3)
    return 1.-2.*(flip&1) if phi==math.pi else np.exp(-1j*phi*flip)

def rot(t):
    c,s=math.cos(t),math.sin(t)
    return np.array([[c,-s],[s,c]])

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
    def pair(self,j,phase):
        if not self.left:
            a=self.A[j+1].transpose(2,1,0)
            b=self.A[j].transpose(2,1,0)
        else:a,b=self.A[j:j+2]
        h,k=a.shape[0],b.shape[2]
        t=a.reshape(2*h,-1)@b.reshape(-1,2*k)
        t[1::2,k:]*=phase
        u,s,v=np.linalg.svd(t,full_matrices=False)
        rank=min(self.cap,max(1,np.count_nonzero(s>1.e-14)))
        tail=float(s[rank:]@s[rank:]);self.discarded.append(tail)
        aa=u[:,:rank].reshape(h,2,rank)
        bb=((s[:rank]/np.linalg.norm(s[:rank]))[:,None]*v[:rank]).reshape(rank,2,k)
        if not self.left:aa,bb=bb.transpose(2,1,0),aa.transpose(2,1,0)
        self.A[j],self.A[j+1]=aa,bb
    def evolve(self,t,left=0,right=0,phi=math.pi):
        L,m=t.shape
        phase=-1. if phi==math.pi else np.exp(-1j*phi)
        if phi!=math.pi:self.A=[v.astype(complex) for v in self.A]
        Z=np.diag([1.,phase])
        for row in t:
            for j,theta in enumerate(row):self.single(j,rot(theta))
            if left:self.single(0,Z)
            if right:self.single(m-1,Z)
            for j in (range(m-1) if self.left else range(m-2,-1,-1)):self.pair(j,phase)
            self.left=not self.left
            for j,theta in enumerate(row):self.single(j,rot(-theta))
    def dense(self):
        y=np.ones((1,1))
        for a in reversed(self.A):
            d=a.shape[0];y=(y@a.transpose(1,0,2).reshape(d*2,-1).T).reshape(-1,d)
        y=y[:,0]
        assert abs(np.linalg.norm(y)-1.)<2.e-11
        return y

def dense_run(x,t,left=0,right=0,phi=math.pi):
    """Exact normalized amplitude on one differing run."""
    k=t.shape[1];z=cz_phase(k,left,right,phi)
    p=np.zeros(1<<k,dtype=z.dtype);p[x]=1.
    for theta in t:
        p=dense_rot(p,theta)
        p*=z
        p=dense_rot(p,-theta)
    return p

def decomposition(x,xp,t,phi=math.pi):
    for start,k,u,l,r in runs(t.shape[1],x,xp):
        yield start,k,dense_run(u,t[:,start:start+k],l,r,phi)

def draw(x,xp,t,rng,phi=math.pi):
    """One exact row-A sample conditional on x,xp. The angle table is shared."""
    out=x
    for start,k,p in decomposition(x,xp,t,phi):
        label=int(rng.choice(len(p),p=abs(p)**2))
        mask=((1<<k)-1)<<start
        out=(out&~mask)|(label<<start)
    return out

def full(x,xp,t,phi=math.pi):
    """Materialize A amplitudes on valid logical states only for validation."""
    m=t.shape[1];z=np.arange(1<<m);frozen=(~(x^xp))&((1<<m)-1)
    p=(((z^x)&frozen)==0).astype(complex)
    for start,k,q in decomposition(x,xp,t,phi):p*=q[(z>>start)&((1<<k)-1)]
    # Global phase from adjacent frozen 1s matters for the signed-amplitude check.
    w=x&frozen
    return p*np.exp(-1j*phi*(w&(w>>1)).bit_count()*len(t))

def brute(x,xp,t,phi=math.pi):
    """Direct two-row state for small tests, including the unused states."""
    m=t.shape[1];D=1<<m;idx=np.arange(D*D)
    v=np.zeros(D*D,dtype=complex);v[x+xp*D]=1.
    phase=np.ones(D*D,dtype=complex)
    for j in range(m-1):phase[((idx>>j)&3)==3]*=np.exp(-1j*phi)
    def app(j,a):
        u=idx[(((idx>>j)&1)==0)&(((idx>>(m+j))&1)==1)]
        w=u^(1<<j)^(1<<(j+m))
        c=math.cos(a);s=math.sin(a)
        v[u],v[w]=c*v[u]-s*v[w],s*v[u]+c*v[w]
    for r in t:
        for j,a in enumerate(r):app(j,a)
        v*=phase
        for j,a in enumerate(r):app(j,-a)
    y=np.arange(D)
    q=v[y+D*(x^xp^y)]
    assert abs(np.vdot(q,q)-1)<1e-10
    return q

def check():
    rng=np.random.default_rng(489115)
    worst=[0.,0.,0.]
    for m in range(1,8):
        for k in range(6):
            x=int(rng.integers(1<<m));xp=int(rng.integers(1<<m))
            if k==0:xp=x
            if k==1:xp=(1<<m)-1-x
            L=[1,2,3,5,7,9][k]
            t=angles(m,m,L,float(rng.uniform(.03,1.25)),float(rng.uniform(0,.8)))
            for phi in [math.pi,math.pi/2,1.69]:
                w=full(x,xp,t,phi)
                worst[0]=max(worst[0],float(np.max(abs(w-brute(x,xp,t,phi)))))
                for i,r,v,b,c in runs(m,x,xp):
                    wave=dense_run(v,t[:,i:i+r],b,c,phi);state=MPS(r,v,1<<(r//2))
                    state.evolve(t[:,i:i+r],b,c,phi)
                    worst[1]=max(worst[1],float(np.max(abs(wave-state.dense()))))
            q=full(x,xp,np.repeat(t[:1],2,axis=0))
            worst[2]=max(worst[2],float(np.max(abs(q-np.eye(1,1<<m,x)[0]))))
    assert max(worst)<2e-11
    print('126 direct comparisons. Maximum run, MPS and two-identical-sweep errors',worst,flush=True)
    return worst

def component_metrics(x,xp,t,caps=(8,16),phi=math.pi):
    q={str(c):[] for c in caps};f={str(c):[] for c in caps}
    spectra=[];sz=[];row_ent=0.;row_rank999=1
    for i,r,v,left,right in runs(t.shape[1],x,xp):
        theta=t[:,i:i+r]
        wave=dense_run(v,theta,left,right,phi)
        e=spectrum(wave,r);spectra.append(e);sz.append(r)
        # Across A | B the Schmidt masses are the computational probabilities.
        prob=abs(wave)**2;prob=prob[prob>0];prob/=prob.sum()
        row_ent-=float(prob@np.log2(prob))
        if r==t.shape[1]:row_rank999=int(np.searchsorted(np.cumsum(np.sort(prob)[::-1]),.999)+1)
        for cap in caps:
            state=MPS(r,v,cap)
            state.evolve(theta,left,right,phi);est=state.dense()
            q[str(cap)].append(float(.5*np.sum((abs(wave)-abs(est))**2)))
            f[str(cap)].append(float(abs(np.vdot(wave,est))**2))
    # Products have multiplicative Bhattacharyya affinity and state fidelity.
    def H(nums):return float(math.sqrt(-math.expm1(sum(math.log1p(-min(v,1.-1.e-16)) for v in nums)))) if nums else 0.
    return dict(lengths=sz,largest=max(sz,default=0),terms=sum(1<<v for v in sz),
        row_entropy=row_ent,row_rank999=(row_rank999 if sz==[t.shape[1]] else None),
        rank999=max((z['rank999'] for z in spectra),default=1),
        entropy=max((z['entropy'] for z in spectra),default=0.),
        H={k:H(v) for k,v in q.items()},fidelity={k:float(np.prod(v)) for k,v in f.items()})

def stress():
    rows=[];rng=np.random.default_rng(901258)
    for m in [8,12,16,18,20]:
        x=int(rng.integers(1<<m));xp=(1<<m)-1-x
        for a in [.55,.70]:
            for L in [1,m,2*m]:
                for phi in [math.pi,math.pi/2]:
                    row=dict(m=m,bits=1,L=L,a=a,u=0.,x=x,xp=xp,phi=phi,
                             **component_metrics(x,xp,angles(m,1,L,a),caps=(2,8,16),phi=phi))
                    rows.append(row);show(row)
    return rows
def show(row):
    print('rows %.4f/%d phi %.3f m %2d L %2d a %.3f x %d r999 %d entropy %.6f H2 %.7g H8 %.7g H16 %.7g'%(row['row_entropy'],row['row_rank999'],row['phi'],row['m'],row['L'],row['a'],row['x'],row['rank999'],row['entropy'],row['H']['2'],row['H']['8'],row['H']['16']),flush=True)
if __name__=='__main__':
    check()
    if '--check' in sys.argv:sys.exit()
    path=Path(__file__).with_suffix('.json')
    if '--read' in sys.argv:
        for r in json.loads(path.read_text()): show(r)
        sys.exit()
    rows=stress()
    if '--save' in sys.argv:path.write_text(json.dumps(rows,indent=1))
    else:
        for x,y in zip(rows,json.loads(path.read_text()),strict=True):
            for k in ['8','16']:assert abs(x['H'][k]-y['H'][k])<1e-6
