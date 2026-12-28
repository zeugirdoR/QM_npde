"""Fast exact readout for maximally entangled balanced histories, even m."""
from functools import lru_cache
import numpy as np
from turns import walsh
import hm_graph,memory as hm,twopop as tp
@lru_cache(4)
def plan(m):
    assert m%2==0
    P=hm_graph.phase(m);f=walsh(P)
    assert np.max(np.abs(abs(f)-1.))<1.e-12
    f=np.sign(f);D=len(P);k=np.arange(D);perm=k.copy();col=f.copy()
    for i in range(m):
        b=1<<i;perm^=(f[k^b]*f*f[b]*f[0]<0).astype(int)<<i
        col*=1.-2.*((k>>i)&1)
    dots=np.zeros((D,m))
    for j in range(1,m):
        sub=k[k% (1<<j)!=0]
        anc=((sub>>(j+1))<<(j+1))+(1<<j)
        dots[sub,j]=f[sub]*f[anc]*(perm[sub]==perm[anc])
    return f,col,perm,dots
def law(X):
    f,col,idx,dots=plan(X.m)
    u=hm_graph.phase(X.m)*X.a
    lam=f*walsh(col*u)[idx];q=np.empty_like(X.w)
    assert all(a.flags.c_contiguous and a.dtype==np.float64 and a.shape==q.shape for a in (X.c,X.sn,X.w))
    hm.lib().moments(X.m,1,*[a.ctypes.data for a in (dots,X.c,X.sn,X.w,q)])
    return tp.normalize((u@u)*X.r**2+q+2*X.r*X.inverse(X.w*lam))
