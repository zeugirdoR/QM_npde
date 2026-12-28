"""Sparse normalized cubic echo. Run as a script for independent checks.

G = [[A,B],A] is a sum of adjacent two-site blocks K. A and B are the
aligned and shifted first derivatives. The aligned generators commute,
so only the two touching each B_i contribute to its double commutator.
K changes one A bit and either zero or two adjacent B bits. A complete
reference row thus needs only m+1 output rows. A retained excited column
needs at most m+1 output columns. Cutoff h uses O(D*m**(h+1)) working
memory and O(D*m**(h+2)) work for fixed h>=1, excluding the common seed.

For H=I+t^3 G, skew symmetry gives ||Hv||>=||v||. Since ||K||=5, the
squared norm of the omitted output is at most r=(1+25*m^2*t^6)*rho.
When r<1, the angle between the full and retained output is acute and
its squared sine is at most r (project full onto the retained line).
Hellinger distance after a common readout is bounded by sqrt(1-sqrt(1-r)).
The guarantee compares the two normalized cubic models, not the full echo.
"""
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import numpy as np
import hm_graph,op


@lru_cache(None)
def block():
    # A label is 4*(A_i + 2*A_j) + B_i + 2*B_j, j=i+1.
    A,B=np.zeros((2,16,16),dtype=np.int32)
    for x in range(16):
        for shift in [0,1]:
            if (x&(1<<shift)) and not (x&(4<<shift)):
                y=x^(5<<shift)
                A[y,x]=1
                A[x,y]=-1
        if x&1 and not x&8:
            y=x^11
            B[y,x]=1
            B[x,y]=-1
    K=A@B-B@A
    G=K@A-A@K
    assert np.isclose(np.linalg.norm(G,2),5)
    terms=[]
    for y,x in zip(*np.nonzero(G)):
        assert ((x^y)>>2) in (1,2) and ((x^y)&3) in (0,3)
        terms.append([x//4,x%4,y//4,y%4,G[y,x]])
    assert len(terms)==20
    return np.array(terms,dtype=np.int32)


@lru_cache(18)
def layout(m,cut):
    D=1<<m
    ix=np.array([j for j in range(D) if j.bit_count()<=cut],dtype=np.int32)
    shifts=np.array([(1<<i)^(1<<((i+1)%m)) for i in range(m)],dtype=np.int32)
    targets=np.unique(np.r_[ix,(ix[:,None]^shifts).ravel()])
    dest=np.zeros(D,dtype=np.int32)
    dest[targets]=np.arange(len(targets))
    T=np.zeros((m+1,D))
    T[np.arange(m+1),np.r_[0,1<<np.arange(m)]]=1.
    return ix,targets,dest,T


@lru_cache(1)
def library():
    path=Path(__file__).resolve().with_name('libho_sparse.so')
    if not path.exists():return None
    f=ct.CDLL(str(path)).ho_sparse
    f.argtypes=[ct.c_int]*3+[ct.c_double]+[ct.c_void_p]*11
    f.restype=None
    return f


def _numpy(X,ix,targets,dest,src,u,z,R,C):
    D=len(u)
    R[0]=u
    C[dest[ix]]=src
    labels=np.arange(D)
    for i in range(X.m):
        h=(i+1)%X.m
        l,r=1<<i,1<<h
        tile=labels[(labels&(l|r))==0]
        masks=(0,l,r,l+r)
        for a,b,j,k,v in block():
            oldA,oldB,newA,newB=masks[a],masks[b],masks[j],masks[k]
            if not oldA:
                R[1+(i if newA==l else h),tile+newB]+=z*v*u[tile+oldB]
            sel=np.flatnonzero((ix&(l+r))==oldB)
            C[np.ix_(dest[ix[sel]^oldB^newB],tile+newA)] += z*v*src[np.ix_(sel,tile+oldA)]
    C[:,np.r_[0,1<<np.arange(X.m)]]+=R[:,targets].T
    R[:,targets]=0.
    V=X.inverse(C)
    return np.einsum('jk,jk->k',V,V)


def approximate(X,t,cut=2,*,use_cpp=True):
    """Return normalized cubic law, H bound vs unpruned cubic law, omitted mass."""
    m=X.m
    if m<2 or not 0<=cut<=m or not np.isfinite(t):
        raise ValueError('Need m>=2, a valid weight cutoff and a finite angle')
    D=1<<m
    ix,targets,dest,T=layout(m,cut)
    _,Z,tail=op.sparse_kernel(m,cut,op.P[1:])
    rho=float(min(1.,(X.w*X.w)@tail)) if cut<m else 0.
    z=float(t)**3
    a=min(1.,(1.+(5*m*z)**2)*rho)
    bound=float(np.sqrt(a/(1.+np.sqrt(1.-a))))
    if rho>=1.-1.e-13:return X.r**2,1.,rho
    u=np.ascontiguousarray(hm_graph.phase(m)*X.a)
    src=np.ascontiguousarray(op.rotate(Z.T*X.w,.015))
    R=np.zeros((m+1,D))
    C=np.zeros((len(targets),D))
    f=library() if use_cpp else None
    if f is None:
        y=_numpy(X,ix,targets,dest,src,u,z,R,C)
    else:
        y=np.zeros(D)
        inputs=(ix,targets,dest,block(),src,u,X.c,X.sn,R,C,y)
        assert all(x.flags.c_contiguous and x.dtype==('int32' if j<4 else 'float64')
                   for j,x in enumerate(inputs))
        f(m,len(ix),len(targets),z,*[x.ctypes.data for x in inputs])
    if len(targets)<D:
        Y=X.inverse(T)
        y+=np.sum(Y*((R@R.T)@Y),axis=0)
    np.maximum(y,0.,out=y)
    y/=y.sum()
    return y,bound,rho


def check():
    import dynamic as dy,memory as hm,interleaved as il,il_verify
    rng=np.random.default_rng(8362)
    worst=np.zeros(3)
    total=0
    for m in range(2,9):
        D=1<<m
        pairs=[list(il_verify.pairlist(m,second)) for second in (False,True)]
        def J(x,n):
            y=np.zeros_like(x)
            for a,b in pairs[n]:
                y[a]-=x[b]
                y[b]+=x[a]
            return y
        def dense(x,t):
            X0=x.ravel()
            a=J(X0,0)
            G=2.*J(J(a,1),0)-J(J(J(X0,1),0),0)-J(J(a,0),1)
            v=X.inverse((X0+t**3*G).reshape(D,D).T)
            y=np.sum(v*v,axis=0)
            return y/y.sum()
        for t in (-.24,.12,.01,.5):
            r=np.sqrt(rng.dirichlet(2*np.ones(D)))
            s=rng.normal(size=D)
            s-=r*(s@r)
            v=rng.normal(size=D)
            q=np.hypot(np.linalg.norm(s),np.linalg.norm(v))
            X=hm.Data(dy.Frame(r),v/q,s/q)
            raw=il.Joint(X).x
            ref=dense(raw,t)
            for h in sorted(set([0,1,2,m])):
                full=raw.copy()
                full[1:,[j for j in range(D) if j.bit_count()>h]]=0.
                target=dense(full,t)
                u,b,_=approximate(X,t,h)
                u2=approximate(X,t,h,use_cpp=False)[0]
                H=np.linalg.norm(np.sqrt(u)-np.sqrt(ref))/np.sqrt(2.)
                worst=np.maximum(worst,[np.max(abs(u-target)),np.max(abs(u2-target)),H-b])
                total+=1
    print('Sparse cubic checks',total,'C++ enabled',library() is not None,
          'peak errors (preferred, NumPy, positive bound excess)',worst)
    assert max(worst)<3.e-12


if __name__=='__main__':check()
