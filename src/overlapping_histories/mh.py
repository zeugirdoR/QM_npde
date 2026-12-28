"""Many-excitation inference from a row-addressed collision echo."""
import ctypes as ct, numpy as np,json
from pathlib import Path
from functools import lru_cache
from roots import Grid
@lru_cache(None)
def lib():
    f=ct.CDLL(str(Path(__file__).resolve().with_name('libmh.so'))).act
    f.argtypes=[ct.c_int]*4+[ct.c_void_p]*2;f.restype=None
    return f
def angles(m,bits,a,L=None):
    if L is None:L=m
    j=np.arange(m);l=np.arange(L)[:,None]
    return a*2.**(-(j%bits))*(1.+.25*np.cos((l+1)*(j+1)))*(-1.)**((l+j)%2)
def act(X,theta,inverse=False):
    L,m=theta.shape;D=1<<m
    assert X.shape[0]==D and X.dtype in (np.float64,np.complex128) and X.flags.c_contiguous
    assert theta.flags.c_contiguous and theta.dtype==np.float64
    lib()(m,X.nbytes//(8*D),L,int(inverse),theta.ctypes.data,X.ctypes.data)
    return X
@lru_cache(None)
def count(m):return np.array([i.bit_count() for i in range(1<<m)])
def launch(g,a,L=None):
    return act(np.eye(g.M),angles(g.m,g.bits,a,L))
def kernel(g,a,t,V=None,L=None,sub=None):
    # sub can index one column or a vector of columns.
    if V is None:V=launch(g,a,L)
    phase=np.exp(-1j*t*count(g.m))[:,None]
    v=V if sub is None else V[:,np.atleast_1d(sub)]
    u=act(np.ascontiguousarray(phase*v),angles(g.m,g.bits,a,L),True)
    z=np.abs(u)
    return np.square(z,out=z)
def midpoint(V):
    w=V*V
    return w.T@w
def second(g,a,V=None,L=None):
    # The phase-shift Taylor coefficient. Normalize by the largest escape rate.
    if V is None:V=launch(g,a,L)
    G=act(np.ascontiguousarray(count(g.m)[:,None]*V),angles(g.m,g.bits,a,L),True)
    G*=G;np.fill_diagonal(G,0.);rate=G.sum(axis=0);r=max(rate.max(),1e-30)
    G/=r;np.fill_diagonal(G,1.-rate/r)
    return G,r
def flip(P,rates):
    Q=P.copy()
    for j,f in enumerate(rates):
        n=1<<j;v=Q.reshape(-1,n*2)
        u=f*(v[:,n:]-v[:,:n]);v[:,:n]+=u;v[:,n:]-=u
    return Q
def rates(g,key,a,t,L=None):
    A=angles(g.m,g.bits,a,L)
    if key=='free':return np.sin(2*A.sum(axis=0))**2*np.sin(t/2)**2
    if key=='pop':return .5*(1.-np.prod(np.cos(2*A)**2,axis=0))
    if key=='smooth':return a*2.**(-t*(np.arange(g.m)%g.bits))
    raise KeyError(key)
def marginal_rates(K):
    D=len(K);n=np.arange(D)
    return np.array([2*K[np.ix_(n[(n>>j)&1==0],n[(n>>j)&1==1])].sum()/D for j in range(D.bit_length()-1)])
def apply(P,g,key,cfg,K=None):
    a,t,lam=cfg
    if not lam:return P.copy()
    if K is not None:q=P@K.T if K.ndim==2 else flip(P,K)
    elif key in ['pop','free','smooth']:q=flip(P,rates(g,key,a,t))
    elif key=='local':
        from mh_local import local
        q=np.stack([local(x,g.bits,a,t,g.m) for x in P])
    elif key=='product':q=flip(P,marginal_rates(kernel(g,a,t)))
    else:
        mat={'net':lambda:kernel(g,a,t),'pinch':lambda:midpoint(launch(g,a)),'second':lambda:second(g,a)[0]}[key]()
        q=P@mat.T
    return P+lam*(q-P)
def policy(n):
    db=json.loads(Path(__file__).with_name('mh_policy.json').read_text())
    return db[str(min(map(int,db),key=lambda k:abs(np.log(k/n))))]
def fit(X,bits=1,key='net',cfg=None,shots=None,rng=None):
    X=np.asarray(X,float)
    if X.ndim!=2 or len(X)<2 or X.shape[1]<2 or not isinstance(bits,int) or bits<1:raise ValueError('Use unit cube rows and positive integer bits')
    g=Grid(X.shape[1],bits)
    if g.m>12:raise ValueError('Dense kernel capped at 12 logical bits')
    p=g.counts(X)/len(X)
    if cfg is None:cfg=policy(len(X))[key]
    q=apply(p[None,:],g,key,cfg)[0]
    assert q.min()>-1e-12 and abs(q.sum()-1)<1e-10
    q=q.clip(min=0);q/=q.sum()
    if shots is not None:
        if not isinstance(shots,int) or shots<1:raise ValueError('Need a positive number of shots')
        q=(np.random.default_rng() if rng is None else rng).multinomial(shots,q)/shots
    return g,q

def draw_program(X,bits,rng,*,cfg=None):
    """One independent raw-input shot. Sample the bypass before the circuit."""
    from interferometer_programs.build import circuit,row_label
    X=np.asarray(X)
    if X.ndim!=2 or len(X)<1 or X.shape[1]<2 or not isinstance(bits,int) or bits<1:
        raise ValueError('Use a data matrix with positive bits')
    m=bits*X.shape[1];x=row_label(X[int(rng.integers(len(X)))].tolist(),bits)
    a,t,lam=policy(len(X))['net'] if cfg is None else cfg
    if not 0<=lam<=1:raise ValueError('Invalid mixing weight')
    if rng.random()<lam:return circuit(x,m,bits,m,a,t)
    prep=['OPENQASM 2.0;', 'include "qelib1.inc";', f'qreg q[{2*m}];',f'creg c[{m}];']
    prep.extend(f'x q[{2*j+((x>>j)&1)}];' for j in range(m))
    prep.extend(f'measure q[{2*j+1}] -> c[{j}];' for j in range(m))
    return '\n'.join(prep)+'\n'
