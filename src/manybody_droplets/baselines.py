"""Classical estimators delivering the same normalized cell-density table."""
import numpy as np
from scipy.ndimage import gaussian_filter
from roots import fwht,target,validation_loss

def hist(g,X):
    return g.counts(X)/len(X)

def gaussian(g,X):
    tr,val,full=g.split(X)
    def smooth(n,bw,mode):
        p=n.reshape((g.B,)*g.d)/n.sum()
        z=gaussian_filter(p,bw,mode=mode).ravel() if bw else p.ravel()
        return z/z.sum()
    choices=[(0,'reflect')]+[(bw,mode) for mode in ['reflect','wrap'] for bw in (.3,.4,.5,.625,.75,1.,1.5,2.)]
    best=min(choices,key=lambda q:validation_loss(smooth(tr,*q),val))
    return smooth(full,*best)

def walsh(g,X):
    tr,val,full=g.split(X)
    def path(n):
        w=fwht(target(n))
        order=np.argsort(-abs(w))
        for cutoff in sorted({1<<k for k in range(g.m+1)} | {3<<k for k in range(g.m-1)}):
            kept=order[:cutoff]
            z=np.zeros_like(w);z[kept]=w[kept]
            r=np.maximum(fwht(z),0.)
            yield r*r/(r@r)
    choice=int(np.argmin([validation_loss(p,val) for p in path(tr)]))
    return next(p for i,p in enumerate(path(full)) if i==choice)

def dirichlet(g,X):
    tr,val,full=g.split(X)
    alphas=[.01,.1,.25,.5,1.,2.,4.,8.,16.,32.,128.,1024.]
    best=min(alphas,key=lambda a:validation_loss(target(tr,a)**2,val))
    return target(full,best)**2
