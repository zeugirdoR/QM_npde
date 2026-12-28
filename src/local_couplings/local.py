"""Self-dual escort fit with one coherently reused two-level memory."""
import numpy as np
from math import sqrt
from scipy.optimize import brentq
from roots import Grid,validation_loss
BETA=.49
ALPHA=.01
STOPS=(1,2,4,8,16,32,64)
# A compiled implementation is optional. Pure NumPy uses the same update.
import ctypes,os
from pathlib import Path
LIB=Path(__file__).resolve().with_name('engine.so')
NATIVE=LIB.exists() and os.environ.get('NUMPY_ONLY')!='1'
if NATIVE:
    native=ctypes.CDLL(str(LIB)).update_gates
    mat=np.ctypeslib.ndpointer(dtype='float64',flags=('C_CONTIGUOUS','WRITEABLE'))
    native.argtypes=[ctypes.c_int,ctypes.c_int,mat,mat,mat]
    native.restype=None

def models(ids,M):
    """Four correlated model roots, leaving out one contiguous quarter each."""
    counts=np.array([np.bincount(group,minlength=M) for group in np.array_split(ids,4)])
    leave=counts.sum(axis=0)-counts+ALPHA
    return np.sqrt(leave/leave.sum(axis=1,keepdims=True))

def root(psi):
    return np.sqrt(psi[:,0]**2+psi[:,1]**2)
def action(F,e):
    """Rows of F are model roots. Optimize unnormalized z exactly."""
    d=1.-F@e
    z=np.maximum(0.,1.-2*BETA*d)
    return 2*np.sum((z-1)**2)+8*BETA*(z@d),z

def unrestricted(F):
    """Positive-orthant global optimum for 2 beta < 1, from a four-by-four Gram solve."""
    g=F@F.T; b=2*BETA
    val,U=np.linalg.eigh(g);val=np.maximum(0.,val)
    a=U.T@np.full(len(F),1.-b)
    def residual(L):
        return np.sum(val*(a/(L-b*val))**2)-1.
    lo=np.nextafter(b*val[-1],np.inf)
    L=brentq(residual,lo,2.*len(F)+1.,xtol=1e-14)
    e=F.T@(U@(a/(L-b*val)))
    return e/np.linalg.norm(e)

def classical(g,X):
    return unrestricted(models(g.labels(X),g.M))**2

def init(g,mode='joint'):
    # Deterministic, data-free nonidentity seed for the local coordinate search.
    # G operates in the index 2*signal_bit + memory_bit.
    if mode not in ['joint','product']:raise ValueError(mode)
    seq=[]
    for t,j in enumerate(list(range(g.m))+list(range(g.m-2,-1,-1))):
        a=.14*np.cos(1.13*t+.2);d=.12*np.sin(1.87*t+.3)
        R=np.eye(4);V=np.eye(4)
        if mode=='joint':
            R[2:,2:]=rot(a)
            V[np.ix_([1,3],[1,3])]=rot(d)
        seq.append((j,V@R))
    return seq

def rot(a):
    return np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])

def flat(x,j):
    # Address pairs over one signal bit and the memory, row order (0,0),(0,1),(1,0),(1,1).
    return x.reshape(-1,2,1<<j,2).transpose(1,3,0,2).reshape(4,-1)
def unflat(x,j):
    return x.reshape(2,2,-1,1<<j).transpose(2,0,3,1).reshape(-1,2)
def forward(g,seq):
    y=np.zeros((g.M,2));y[:,0]=1./sqrt(g.M)
    for j,A in seq:y=unflat(A@flat(y,j),j)
    return y

def update(C,B,old,mode):
    if mode=='product':
        # One local Y rotation on the signal, tensored with I on memory.
        t=C.reshape(2,-1)@B.reshape(2,-1).T
        r=rot(np.arctan2(t[1,0]-t[0,1],t.trace()))
        return np.kron(r,np.eye(2))
    S=C@B.T
    # Tiny proximal tie breaker favors the previous matrix in null directions.
    # It preserves monotonicity. The learned gate is in SO(4).
    u,sv,vh=np.linalg.svd(S+1.e-10*old,full_matrices=False)
    if np.linalg.det(u@vh)<0.:u[:,-1]*=-1
    return u@vh

def sweep(g,F,seq,psi,mode='joint'):
    e=root(psi);value,z=action(F,e)
    w=z@F
    T=psi*(w/np.where(e>0,e,1.))[:,None]
    zero=e==0
    if zero.any():T[zero,0]=w[zero]
    if NATIVE:
        gates=np.stack([G for j,G in seq])
        assert gates.shape==(2*g.m-1,4,4) and psi.shape==T.shape==(g.M,2)
        assert g.m<29 and all(j==min(i,2*g.m-2-i) for i,(j,_) in enumerate(seq))
        psi=psi.copy()
        native(g.m,int(mode=='product'),gates,psi,np.ascontiguousarray(T))
        seq[:]=[(item[0],A) for item,A in zip(seq,gates)]
        val,_=action(F,root(psi))
        if val>value+2.e-10:raise ArithmeticError((value,val))
        return psi,val
    # From the output, undo the pre-update gate on the old state and the new
    # gate on the fixed tangent target. No stored forward activation tape.
    for i in range(len(seq)-1,-1,-1):
        j,G=seq[i]
        B=G.T@flat(psi,j);C=flat(T,j)
        W=update(C,B,G,mode)
        seq[i]=(j,W)
        T=unflat(W.T@C,j);psi=unflat(B,j)
    psi=forward(g,seq)
    val,_=action(F,root(psi))
    if val>value+2.e-10:raise ArithmeticError((value,val))
    return psi,val

def path(g,F,stops=STOPS,mode='joint'):
    seq=init(g,mode)
    psi=forward(g,seq)
    trace=[float(action(F,root(psi))[0])]
    for step in range(1,max(stops)+1):
        psi,v=sweep(g,F,seq,psi,mode);trace.append(float(v))
        if step in stops:
            yield step,root(psi)**2,list(seq),trace.copy()

def solve(g,ids,k,mode='joint'):
    return next(path(g,models(ids,g.M),(k,),mode))

def fit(g,X,mode='joint',meta=False):
    ids=g.labels(X);split=3*len(ids)//4;va=np.bincount(ids[split:],minlength=g.M)
    F=models(ids[:split],g.M)
    best=min(path(g,F,mode=mode),key=lambda item:validation_loss(item[1],va))[0]
    k,q,seq,trace=solve(g,ids,best,mode)
    if meta:return q,seq,dict(stop=k,trace=trace)
    return q
