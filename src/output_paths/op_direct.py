"""Single-angle calculation used for measuring time to one output law."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import op,hm_graph,numpy as np,twopop as tp
@lru_cache(None)
def library():
    f=ct.CDLL(str(Path(__file__).resolve().with_name('libop_direct.so'))).single
    f.argtypes=[ct.c_int]*2+[ct.c_double]+[ct.c_void_p]*6;f.restype=None
    return f
def law(X,t,kind='net',angles=op.P[1:]):
    u=hm_graph.phase(X.m)*X.a;resid=0.
    if kind=='history':
        Z,diag,mu=op.dephased(X.m,angles)
        a=np.zeros_like(u);a[0]=diag@X.a/np.sqrt(mu[0]) if mu[0]>0 else 0.
        resid=u@u-a@a;u=a
    elif kind in ('sparse1','sparse2'):
        ix,Z,tail=op.sparse_kernel(X.m,int(kind[-1]),angles)
        v=u[ix];resid=(X.w**2)@tail+max(0.,u@u-v@v);u=v
    else:Z=op.kernel(X.m,angles)
    D=len(X.w);q=np.zeros(D);args=[Z,u,X.w,X.c,X.sn,q]
    assert all(v.dtype==np.float64 and v.flags.c_contiguous for v in args)
    assert Z.shape==(D,len(u)) and u.ndim==1
    library()(D,len(u),t,*[v.ctypes.data for v in args])
    return tp.normalize(q+resid*X.r**2)
