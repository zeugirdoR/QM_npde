"""Sparse simulation of a periodic heat filter applied to an empirical square-root state.
Axis order is the order of the columns. One-dimensional inputs are bin labels, not floats.
The direct quantum-state check is deliberately limited to small grids.
"""
import numpy as np
from pathlib import Path
from time import perf_counter
from itertools import product
import json

def operators(B, tau):
    if B < 2 or tau < 0: raise ValueError('Need B >= 2 and tau >= 0')
    eig = 4*np.sin(np.pi*np.arange(B)/B)**2
    col = np.fft.ifft(np.exp(-tau*eig)).real
    # Remove only nonphysical tiny negative roundoff in the heat kernel.
    assert col.min() > -1e-13
    col = np.maximum(0., col)
    colc = np.fft.ifft(np.sqrt(-np.expm1(-2*tau*eig))).real
    pos = np.arange(B)
    index = (pos[:,None]-pos[None,:])%B
    A,C = col[index],colc[index]
    assert np.allclose(A.T@A+C.T@C, np.eye(B), atol=2.e-13,rtol=0)
    return A,C

def choose(v,rng):
    c=np.cumsum(v)
    if c[-1]<=0: raise ArithmeticError('Zero total weight.')
    s=min(rng.random()*c[-1],np.nextafter(c[-1],0))
    return int(np.searchsorted(c,s,side='right'))

class SparseHeat:
    def __init__(self, rows, B, tau, levels=2):
        z,c=np.unique(np.asarray(rows),axis=0,return_counts=True)
        if z.ndim!=2 or z.size==0 or z.dtype.kind not in 'iu' or z.min()<0 or z.max()>=B:
            raise ValueError('Expected integer rows in [0,B)')
        if type(levels)!=int or levels<0:raise ValueError('Nonnegative integer levels required')
        self.B=B; self.tau=tau; self.d=z.shape[1]; self.T=3**levels
        self.z=z; self.S=len(z); self.root=np.sqrt(c/c.sum())
        self.A,self.C=operators(B,tau)
        self.H=self.A.T@self.A
        # Pairs needed only for the positive all-zero branch.
        pair=self.root[:,None]*self.root[None,:]
        for j in z.T:pair*=self.H[j[:,None],j[None,:]]
        self.p=float(pair.sum())
        if not 0<self.p<=1+1e-12:raise ArithmeticError('Normalizing mass outside (0,1]')
        self.p=min(1.,self.p)
        self.paircdf=np.cumsum(pair.ravel())
        if self.p==1.:
            self.w=float(self.T==1); self.mix=1.-self.w; self.zero=1.
        else:
            logbad=np.log1p(-self.p)
            self.w=np.exp((self.T-1)*logbad)
            self.mix=-np.expm1((self.T-1)*logbad)
            self.zero=-np.expm1(self.T*logbad)
        # Trace out the already processed prefix by constructively or
        # destructively merging equal suffixes on EACH sampled path.
        self.group=[None]*self.d
        suffix=np.zeros(self.S,dtype=int)
        for j in reversed(range(self.d)):
            labels,ids=np.unique(z[:,j]*self.S+suffix,return_inverse=True)
            self.group[j]=(labels//self.S,labels%self.S)
            suffix=ids
        assert np.array_equal(suffix,np.arange(self.S))

    def prefix(self,prefix):
        """Mass for a prefix of cell labels, summing over every flag and remaining label."""
        t=len(prefix)
        if t>self.d or any(x<0 or x>=self.B for x in prefix):raise ValueError('Invalid prefix')
        V=self.root[:,None]*self.root[None,:];R=V.copy()
        for i,j in enumerate(self.z.T):
            if i<t:
                u=self.A[prefix[i],j];v=self.C[prefix[i],j]
                V*=u[:,None]*u[None,:]
                R*=u[:,None]*u[None,:]+v[:,None]*v[None,:]
            else:
                V*=self.H[j[:,None],j[None,:]]
                R*=j[:,None]==j[None,:]
        return float(self.mix*V.sum()/self.p+self.w*R.sum())

    def raw_weights(self,j,amp):
        # Sorting unique suffixes by (current cell, suffix id) is lexicographic.
        label,gid=self.group[j]
        def candidates(op):
            return np.array([np.bincount(gid, weights=u[label]*amp) for u in op])
        v=np.vstack([candidates(self.A),candidates(self.C)])
        return v,(v*v).sum(1)
    def draw(self,rng):
        """Sample one (integer cell, flag string) outcome with no rejection."""
        if rng.random()<self.mix:
            s=min(rng.random()*self.paircdf[-1],np.nextafter(self.paircdf[-1],0))
            h=np.searchsorted(self.paircdf,s,side='right')
            i,j=divmod(int(h),self.S)
            x=[choose(self.A[:,l]*self.A[:,r],rng) for l,r in zip(self.z[i],self.z[j])]
            return x,[0]*self.d
        x=[];f=[];v=self.root
        for j in range(self.d):
            u,w=self.raw_weights(j,v)
            k=choose(w,rng);v=u[k]/np.sqrt(w[k])
            x.append(k%self.B);f.append(k//self.B)
        return x,f

    def raw_word_mass(self,x,f):
        v=self.root
        for j,(cell,flag) in enumerate(zip(x,f)):
            label,gid=self.group[j]
            v=np.bincount(gid,weights=v*(self.A,self.C)[flag][cell,label])
        return float(v[0]**2)
    def joint(self,x,f):
        r=self.raw_word_mass(x,f)
        return self.w*r+(0. if any(f) else self.mix*r/self.p)

def dense(rows,B,tau,levels):
    """Independent dense matrix exponentials and full amplitudes with all flag branches."""
    from scipy.linalg import expm,eigh
    d=rows.shape[1]
    T=np.roll(np.eye(B),1,axis=1)
    L=2*np.eye(B)-T-T.T
    A=expm(-tau*L);lam,V=eigh(L)
    lam[abs(lam)<1.e-12]=0
    C=(V*np.sqrt(-np.expm1(-2*tau*lam)))@V.T
    R=np.vstack([A,C]);U=np.ones((1,1))
    for j in range(d):U=np.kron(U,R)
    ids=np.ravel_multi_index(rows.T,(B,)*d)
    b=np.sqrt(np.bincount(ids,minlength=B**d)/len(ids))
    v=(U@b).astype(complex)
    xi=np.exp(1j*np.pi/3)-1
    good=np.all(np.indices((2*B,)*d)<B,axis=0).ravel()
    for j in range(levels):
        # psi <- (I+xi|psi><psi|) (I+xi Pi_zero) psi
        u=v.copy();u[good]*=1+xi
        v=u+xi*v*np.vdot(v,u)
    assert abs(np.linalg.norm(v)-1)<2e-12
    return abs(v.reshape((2*B,)*d))**2

def smallcheck():
    rng=np.random.default_rng(716005)
    worst=dict(joint=0.,prefix=0.,sequential=0.);nc=0
    for B,d in ((2,3),(4,2),(4,3)):
        rows=rng.integers(0,B,size=(23,d))
        rows[:6]=0
        for tau in (0.,.05,.45):
            for l in (0,1,2):
                alg=SparseHeat(rows,B,tau,l)
                W=dense(rows,B,tau,l);nc+=1
                grid=np.zeros((B,)*d)
                for word in np.ndindex(W.shape):
                    x=tuple(j%B for j in word);f=tuple(j//B for j in word)
                    grid[x]+=W[word]
                    worst['joint']=max(worst['joint'],abs(alg.joint(x,f)-W[word]))
                for n in range(d+1):
                    for prefix in product(range(B),repeat=n):
                        worst['prefix']=max(worst['prefix'],abs(alg.prefix(prefix)-grid[prefix].sum()))
                # Test the normalized conditional sampler, including branches induced by cancellation.
                v=alg.root;pathmass=1.;x=[];f=[]
                for j in range(d):
                    u,w=alg.raw_weights(j,v)
                    worst['sequential']=max(worst['sequential'],abs(w.sum()-1))
                    k=choose(w,rng);pathmass*=w[k];v=u[k]/np.sqrt(w[k])
                    x.append(k%B);f.append(k//B)
                worst['sequential']=max(worst['sequential'],abs(pathmass-alg.raw_word_mass(x,f)))
    assert max(worst.values())<2.e-12
    return dict(cases=nc,max_error=worst)

def largecheck():
    rng=np.random.default_rng(256136)
    B=4;d=32;N=4096;S=64;tau=.025
    support=rng.integers(B,size=(S,d));assert len(np.unique(support,axis=0))==S
    rows=support[rng.integers(S,size=N)]
    ans=[]
    for levels,tau in [(0,tau),(2,tau),(4,tau),(2,B**2*N**(-2/(d+4))/32)]:
        t0=perf_counter()
        alg=SparseHeat(rows,B,tau,levels);t1=perf_counter()
        draws=[alg.draw(rng) for _ in range(96)];t2=perf_counter()
        rootsum=alg.prefix([])
        err=abs(rootsum-1.)
        for x,_ in draws[:4]:
            for j in [0,1,3,7,15,23,31]:
                pre=x[:j]
                err=max(err,abs(alg.prefix(pre)-sum(alg.prefix(pre+[a]) for a in range(B))))
        masses=np.array([alg.prefix(x) for x in support])
        H=np.sqrt(max(0.,1.-np.sqrt(masses/S).sum()))
        goodmass=np.array([(alg.root@np.prod(alg.A[x,alg.z],axis=1))**2/alg.p for x in support])
        Hgood=np.sqrt(max(0.,1.-np.sqrt(goodmass/S).sum()))
        Hraw=np.sqrt(max(0.,1.-alg.root.sum()/np.sqrt(S)))
        j=max(0,int(np.ceil(np.pi/(4*np.arcsin(np.sqrt(alg.p)))-.5)))
        assert err<1e-11 and 0<=H<=1
        ans.append(dict(tau=tau,levels=levels,dimensions=d,bins=B,rows=N,occupied=alg.S,
            p=alg.p,w=alg.w,zero_flag_probability=alg.zero, exact_iterations=j, Hraw=float(Hraw),Hgood=float(Hgood),
            prefix_max_error=err,mass_on_support=masses.sum(),H=float(H),
            setup_ms=1e3*(t1-t0),n_draws=len(draws),draws_ms=1e3*(t2-t1),
            draws_with_zero_flags=sum(not any(f) for _,f in draws),first_three=draws[:3]))
    return ans
if __name__=='__main__':
    out={'dense':smallcheck(),'sparse':largecheck()}
    print(out['dense'])
    for z in out['sparse']:print({k:v for k,v in z.items() if k!='first_three'})
    Path('checks.json').write_text(json.dumps(out,indent=2))
