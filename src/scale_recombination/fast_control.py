"""Small classical model dictionary with universal modal thresholds.

Every fit uses the training rows and validation scores only. Grid probabilities
are always nonnegative and normalized. No population label enters the estimator.
"""
import numpy as np
from scipy.fft import rfftn,irfftn,dctn,idctn
from math import sqrt,log
from roots import validation_loss


def _candidate(g, n, key):
    p=n.reshape((g.B,)*g.d)
    N=n.sum()
    if key=='fourier':
        a=rfftn(p)
        a[np.abs(a)<sqrt(N*log(g.M))]=0.
        a.flat[0]=N
        y=np.maximum(irfftn(a,s=p.shape).ravel(),0.)
    elif key=='cosine':
        a=dctn(np.sqrt(p+.01),norm='ortho')
        a.flat[1:]*=abs(a.flat[1:])>=.5*sqrt(log(g.M))
        y=np.maximum(idctn(a,norm='ortho').ravel(),0.)**2
    elif key=='empirical':
        return n/N
    elif key==0:
        return np.full(g.M,1/g.M)
    else:
        # Aligned coarser dyadic histogram. Sum within each block first.
        b=1<<key
        y=p.reshape((b,g.B//b)*g.d).sum(axis=tuple(range(1,2*g.d,2)))
        shape=(b,1)*g.d
        y=np.broadcast_to(y.reshape(shape),(b,g.B//b)*g.d).ravel()
    return y/y.sum()


def fit(g,X,return_rule=False):
    """Choose on the fixed 75/25 split, then refit on the complete observations."""
    tr,va,n=g.split(X)
    keys=['fourier','cosine','empirical']+list(range(g.bits))
    best=min(keys,key=lambda k:validation_loss(_candidate(g,tr,k),va))
    p=_candidate(g,n,best)
    return (p,best) if return_rule else p
