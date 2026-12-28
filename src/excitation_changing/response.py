"""First two orders at small initial deviations and pair creation, all orders in exchange."""
from functools import lru_cache
import numpy as np
import excitation as ex
@lru_cache(None)
def coefficients(n,b):
    # S = T alpha for the singletons.  a W stores the unordered pairs.
    T=np.eye(n);W=np.zeros((n,n));c,s=np.cos(b),np.sin(b)
    for i,j in ex.pairs(n):
        T[i],T[j]=c*T[i]+s*T[j],c*T[j]-s*T[i]
        old=W[i,j]
        W[i],W[j]=c*W[i]+s*W[j],c*W[j]-s*W[i]
        W[i,i]=W[j,j]=0.
        W[i,j]=W[j,i]=old+1.
        W[:,i]=W[i];W[:,j]=W[j]
    return T[0],W[0]@T,W[0]@W[0]
def second(alpha,a,b):
    u,v,k=coefficients(len(alpha),float(b))
    t=u@alpha+a*(v@alpha);r=np.exp(-2*k*a*a)
    return np.stack([r*np.sin(2*t),r*np.cos(2*t)],axis=-1)
def batch(alpha,a,b):
    r=np.empty((len(a),2))
    for beta in np.unique(b):
        idx=np.where(b==beta)[0]
        r[idx]=second(alpha,a[idx],beta)
    return r
def check():
    rng=np.random.default_rng(33466)
    for n in (4,7,10,13):
        al=rng.uniform(-.7,.7,n);a=.48/np.sqrt(n);b=-1.1/n
        errors=[]
        for scale in (.10,.05,.025,.0125,.00625):
            exact=ex.exact(al*scale,scale*a,b)[0][0]
            y=second(al*scale,a*scale,b)
            errors.append(float(np.linalg.norm(exact-y)))
        slope=np.log2(errors[-2]/errors[-1])
        print(n,errors,'order',slope)
        assert 2.90<slope<3.10
if __name__=='__main__':check()
