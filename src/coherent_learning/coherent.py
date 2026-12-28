"""Unconditional marginal for the two-Droplet circuit. No quantum timing is inferred."""
import numpy as np
from math import sqrt,log
from scipy.fft import fftn
from learner import transform,order

def simulate(g,n,pairs=False,detail=False):
    N=n.sum(); p=n/N
    m=fftn(p.reshape((g.B,)*g.d)).ravel()
    keep=(abs(m)**2>=log(g.M)/N)
    keep[0]=True
    if pairs:keep &= order(g)<=2
    c=transform(g,np.sqrt(p))
    z=c*keep;s=float(np.vdot(z,z).real)
    q=abs(transform(g,z,True))**2+max(0.,1.-s)/g.M
    assert abs(q.sum()-1.)<2.e-11
    if detail:return q,dict(c=c,z=z,keep=keep,mom=m,s=s)
    return q,dict(kept=int(keep.sum()),s=s,margin=float(np.min(abs(abs(m)-sqrt(log(g.M)/N)))))
