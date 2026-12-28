"""Cross-coordinate echo. Independent full states, tensor approximations and Wick contraction."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS']:os.environ[name]='1'
from pathlib import Path
from functools import lru_cache
import math,json,sys,ctypes,itertools
import numpy as np
ROOT=Path(__file__).resolve().parent
def schedule(m,b,a,kappa,u,L):
    d=m//b
    assert d*b==m and L>0
    l=np.arange(L)[:,None];i=np.arange(2*m-1)
    return (np.where(l%2,kappa,1.)*a*2.**(-u*((i//2)//d))*(1+.35*np.sin(l*(i+1))))*((l+i)%2==0)
def order(m,b):
    d=m//b
    return [(k%d)*b+k//d for k in range(m)]
def label(x,xp,m,b):
    return sum((int((x>>j)&1)+2*int((xp>>j)&1))<<(2*k) for k,j in enumerate(order(m,b)))
@lru_cache(maxsize=10)
def index(m,b):
    d=np.arange(1<<(2*m),dtype=np.int32);q=np.zeros_like(d)
    for k,j in enumerate(order(m,b)):q|=((d>>(2*k))&1)<<j
    return q
@lru_cache(maxsize=5)
def phase(n,phi):
    p=np.arange(1<<n,dtype=np.int32)
    t=np.zeros(1<<n,dtype=np.int32)
    for j in range(n-1):t+=((p>>j)&3)==3
    if phi==math.pi:return 1.-2.*(t&1)
    return np.exp(1j*phi*t)
@lru_cache(None)
def accelerator():
    path=ROOT/'xc_dense.so'
    if not path.exists():return None
    f=ctypes.CDLL(str(path)).step;I=ctypes.c_int;P=ctypes.c_void_p
    f.argtypes=[I,I,P,P,P,I];f.restype=None
    return f
def dense(z,t,phi,pop=False,fast=True):
    L,w=t.shape;n=w+1
    assert n<=24 and 0<=z<1<<n and t.dtype==np.float64 and t.flags.c_contiguous
    h=phase(n,phi)
    v=np.zeros(1<<n,dtype=float if pop else h.dtype);v[z]=1.
    if fast and accelerator() is not None:
        accelerator()(n,L,t.ctypes.data,h.ctypes.data,v.ctypes.data,1 if pop else 2 if np.iscomplexobj(h) else 0)
        return v
    def layer(l,sign):
        for j in range(l%2,n-1,2):
            co,si=math.cos(t[l,j]),sign*math.sin(t[l,j])
            v2=v.reshape(-1,4,1<<j)
            x=v2[:,2,:].copy();y=v2[:,1,:].copy()
            if pop:v2[:,2,:]=co**2*x+si**2*y;v2[:,1,:]=co**2*y+si**2*x
            else:v2[:,2,:]=co*x-si*y;v2[:,1,:]=co*y+si*x
    for l in range(L):layer(l,1.)
    if not pop:v*=h
    for l in range(L-1,-1,-1):layer(l,-1.)
    return v
def marginal(v,m,b,pop=False):
    result=np.bincount(index(m,b),weights=v if pop else abs(v)**2,minlength=1<<m)
    assert abs(result.sum()-1.)<1e-9 and min(result)>=-1e-13
    return result
def dist(p,q):return float(np.linalg.norm(np.sqrt(p.clip(min=0))-np.sqrt(q.clip(min=0)))/math.sqrt(2))
def spectrum(v):
    m=(v.size.bit_length()-1)//2
    w=v.reshape(1<<m,1<<m)
    # Use total-number blocks; no alignment assumptions about the compressed MPS.
    index=np.array([i.bit_count() for i in range(1<<m)])
    sel=np.argwhere(abs(w)>1.e-8)
    if not len(sel):raise AssertionError
    a,b=sel[0];N=index[a]+index[b]
    s=np.hstack([np.linalg.svd(w[np.ix_(index==r,index==N-r)],compute_uv=False)
                 for r in range(max(0,N-m),min(m,N)+1)])
    p=np.sort(s*s)[::-1];assert abs(p.sum()-1)<1.e-9
    return dict(rank999=int(np.searchsorted(np.cumsum(p),.999)+1),
                rank99=int(np.searchsorted(np.cumsum(p),.99)+1),
                entropy=float(-p[p>0]@np.log2(p[p>0])),tail16=float(p[16:].sum()))
class MPS:
    """Orthogonality center moved along each layer, two-site SVD on active links."""
    def __init__(self,n,z,cap):
        self.tensors=[np.eye(2)[(z>>j)&1].reshape(1,2,1) for j in range(n)]
        self.cap=cap;self.left=True;self.max_discard=0.;self.max_bond=1
    def pair(self,i,theta,p):
        if not self.left:
            a=self.tensors[i+1].transpose(2,1,0);b=self.tensors[i].transpose(2,1,0)
            theta=-theta
        else:a,b=self.tensors[i:i+2]
        h,k=a.shape[0],b.shape[2]
        if theta or p!=1:
            t=a.reshape(2*h,-1)@b.reshape(-1,2*k)
            if theta:
                c,s=math.cos(theta),math.sin(theta)
                x=t[0::2,k:].copy();y=t[1::2,:k].copy()
                t[0::2,k:]=c*x-s*y;t[1::2,:k]=s*x+c*y
            if p!=1:t[1::2,k:]*=p
            try:u,s,v=np.linalg.svd(t,full_matrices=False)
            except np.linalg.LinAlgError:
                from scipy.linalg import svd
                u,s,v=svd(t,full_matrices=False,lapack_driver='gesvd')
            r=min(self.cap,max(1,np.count_nonzero(s>1.e-14)))
            self.max_discard=max(self.max_discard,float(s[r:]@s[r:]))
            self.max_bond=max(self.max_bond,r)
            aa=u[:,:r].reshape(h,2,r)
            bb=((s[:r]/np.linalg.norm(s[:r]))[:,None]*v[:r]).reshape(r,2,k)
        else:
            q,r=np.linalg.qr(a.reshape(2*h,-1))
            aa=q.reshape(h,2,-1)
            bb=(r@b.reshape(-1,2*k)).reshape(-1,2,k)
        if not self.left:aa,bb=bb.transpose(2,1,0),aa.transpose(2,1,0)
        self.tensors[i],self.tensors[i+1]=aa,bb
    def sweep(self,t,p=1.):
        n=len(self.tensors)
        for i in range(n-1) if self.left else range(n-2,-1,-1):self.pair(i,t[i],p)
        self.left=not self.left
    def evolve(self,t,phi):
        for row in t:self.sweep(row)
        if phi!=math.pi:self.tensors=[v.astype(complex) for v in self.tensors]
        self.sweep(np.zeros(t.shape[1]),-1. if phi==math.pi else np.exp(1j*phi))
        for row in t[::-1]:self.sweep(-row)
        return self
    def dense(self):
        # Contract the halves separately, then join them at the central bond.
        t=self.tensors;n=len(t)//2
        a=np.ones((1,1))
        for v in t[:n]:a=(a@v.reshape(v.shape[0],-1)).reshape(-1,2,v.shape[2]).transpose(1,0,2).reshape(-1,v.shape[2])
        w=np.ones((1,1))
        for v in reversed(t[n:]):w=(w@v.transpose(1,0,2).reshape(-1,v.shape[2]).T).reshape(-1,v.shape[0])
        x=(w@a.T).ravel()
        assert abs(np.linalg.norm(x)-1)<1e-9
        return x
    def draw(self,rng):
        # Sample from the side holding the center, leaving right-isometries behind.
        sites=self.tensors if self.left else [t.transpose(2,1,0) for t in reversed(self.tensors)]
        ans=0;v=np.ones(1)
        for j,t in enumerate(sites):
            cand=(v@t.reshape(t.shape[0],-1)).reshape(2,t.shape[2]);p=np.sum(abs(cand)**2,axis=1)
            bit=int(rng.random()>=p[0]/p.sum());v=cand[bit]/math.sqrt(p[bit])
            ans|=bit<<(j if self.left else len(sites)-1-j)
        return ans
def wick(z,t,phi):
    """Exact occupation probabilities on all 2m sites via the one-particle density."""
    n=t.shape[1]+1;T=np.eye(n)
    for l,row in enumerate(t):
        for j in range(l%2,n-1,2):
            c,s=math.cos(row[j]),math.sin(row[j])
            x,y=T[j].copy(),T[j+1].copy()
            T[j]=c*x+s*y;T[j+1]=c*y-s*x
    A=T[:,np.flatnonzero((z>>np.arange(n))&1)]
    C=A@A.T;M=C.astype(complex)
    for i in range(n):
        for j in range(i):
            coeff={}
            for p,sign in [(i,-1),(j,1)]:
                for k in [p-1,p+1]:
                    if 0<=k<n and k not in [i,j]:coeff[k]=coeff.get(k,0)+sign
            h=[(k,np.exp(1j*v*phi)-1) for k,v in coeff.items() if v]
            y=0j
            for mask in range(1<<len(h)):
                u=[k for b,(k,c) in enumerate(h) if (mask>>b)&1]
                factor=math.prod(c for b,(k,c) in enumerate(h) if (mask>>b)&1)
                y+=factor*np.linalg.det(C[np.ix_([i]+u,[j]+u)])
            M[i,j]=y;M[j,i]=y.conjugate()
    return np.diag(T.T@M@T).real
def test():
    rng=np.random.default_rng(492023)
    worst=np.zeros(5);cases=0
    for m in range(2,8):
        for h in range(4):
            L=[2,3,2*m,3*m][h]
            b=m//2 if m%2==0 else 1;z=int(rng.integers(1<<(2*m)))
            t=schedule(m,b,rng.uniform(.2,1.3),rng.uniform(.5,1.4),rng.uniform(0,1.),L)
            for phi in [np.pi,.5*np.pi,1.781]:
                v=dense(z,t,phi,False,False);w=dense(z,t,phi)
                state=MPS(2*m,z,1<<m).evolve(t,phi)
                pop=dense(z,t,phi,True,False)
                means=[np.sum(abs(v.reshape(-1,2,1<<j)[:,1])**2) for j in range(2*m)]
                pm=marginal(v,m,b);brute=np.zeros(1<<m)
                for u,s in enumerate(v):
                    index=sum(((u>>(2*k))&1)<<i for k,i in enumerate(order(m,b)))
                    brute[index]+=abs(s)**2
                worst=np.maximum(worst,[np.max(abs(w-v)),np.max(abs(v-state.dense())),
                    np.max(abs(pop-dense(z,t,phi,True))),np.max(abs(means-wick(z,t,phi))),np.max(abs(brute-pm))])
                cases+=1
    assert max(worst)<1.e-10,worst
    print('Checks',cases,'dense accelerator, MPS, dephased, Wick, row A',worst,flush=True)
    return worst
def run(m,b,x,xp,a,kappa,u,L,phi,caps=(8,16,32)):
    t=schedule(m,b,a,kappa,u,L)
    z=label(x,xp,m,b);v=dense(z,t,phi)
    pm=marginal(v,m,b);pp=marginal(dense(z,t,phi,True),m,b,True)
    out=dict(m=m,b=b,x=int(x),xp=int(xp),a=a,kappa=kappa,u=u,L=L,phi=phi,
        **spectrum(v),deph=dist(pm,pp),oldmask=float(sum(pm[y] for y in range(1<<m) if (y^x)&~(x^xp))))
    out['mps']={}
    for chi in caps:
        state=MPS(2*m,z,chi).evolve(t,phi)
        w=state.dense()
        out['mps'][str(chi)]=dict(H=dist(pm,marginal(w,m,b)),fidelity=float(abs(np.vdot(v,w))**2),
            max_omitted=state.max_discard,max_bond=state.max_bond)
    return out
def display(r):
    print('m%d b%d x%d x2 %d L%d a%.3g k%.2g u%.2g phi%.3g r%d S%.4g Hdeph %.7g oldbreak %.5g'%(r['m'],r['b'],r['x'],r['xp'],r['L'],r['a'],r['kappa'],r['u'],r['phi'],r['rank999'],r['entropy'],r['deph'],r['oldmask']),
          *['H%s=%.7g'%(k,v['H']) for k,v in r['mps'].items()],flush=True)
def suite():
    rng=np.random.default_rng(80319021);rows=[]
    for m in [4,6,8,10]:
        data=[(0,(1<<m)-1),(sum(1<<j for j in range(0,m,2)),)*2]
        data+=[tuple(map(int,rng.integers(1<<m, size=2))) for _ in range(3 if m<10 else 1)]
        for k,(x,xp) in enumerate(data):
            for L in ([2,2*m,4*m] if k==0 else [2*m]):
                for phi in [math.pi,math.pi/2]:
                    r=run(m,1,x,xp,.8,1,0,L,phi);rows.append(r);display(r)
    return rows
def main():
    path=Path(__file__).with_suffix('.json')
    if '--read' in sys.argv:
        for row in json.loads(path.read_text()):display(row)
        return
    test()
    if '--check' in sys.argv:return
    rows=suite()
    if '--save' in sys.argv:path.write_text(json.dumps(rows,indent=1))
    else:
        for x,y in zip(rows,json.loads(path.read_text()),strict=True):
            assert abs(x['entropy']-y['entropy'])<1e-8
            for c in x['mps']:assert abs(x['mps'][c]['H']-y['mps'][c]['H'])<1e-6
if __name__=='__main__':main()
