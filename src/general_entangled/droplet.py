"""Arbitrary-dimensional compact Droplet KDE and its single-return readout.
Only NumPy is needed. S is the positive definite squared support, not covariance.
"""
import numpy as np
from math import lgamma,pi,log

class Droplet:
    def __init__(self,X,shape,weights=None):
        x=np.asarray(X,dtype=float)
        if x.ndim!=2 or min(x.shape)<1 or not np.isfinite(x).all():
            raise ValueError("X must be a finite n by d array")
        self.X=x.copy()
        n,d=x.shape
        self.n,self.d=n,d
        w=np.ones(n) if weights is None else np.asarray(weights,dtype=float)
        if w.shape!=(n,) or not np.isfinite(w).all() or (w<0).any() or w.max()==0:
            raise ValueError("weights must be finite, nonnegative and have positive sum")
        w=w/w.max()
        self.w=w/w.sum()
        S=np.asarray(shape,dtype=float)
        if S.ndim==0: S=float(S)*np.eye(d)
        if S.shape not in [(d,d),(n,d,d)] or not np.isfinite(S).all() or not np.allclose(S,S.swapaxes(-1,-2)):
            raise ValueError("Use a positive squared radius, SPD matrix or n SPD matrices")
        self.common=S.ndim==2
        self.L=np.linalg.cholesky((S+S.swapaxes(-1,-2))/2)
        logdet=np.log(np.diagonal(self.L,axis1=-2,axis2=-1)).sum(axis=-1)
        with np.errstate(divide='ignore'):
            z=np.log(self.w)-logdet
        norm=np.logaddexp.reduce(z)
        self.logscale=lgamma(d/2+3)-log(2)-d/2*log(pi)+norm
        self.p=np.exp(z-norm)
        self.p/=self.p.sum()
        self.centers=np.linalg.solve(self.L,x.T).T if self.common else None
    def _offsets(self,x):
        x=np.asarray(x,dtype=float)
        if x.shape!=(self.d,) or not np.isfinite(x).all(): raise ValueError("one d-vector required")
        if self.common: return np.linalg.solve(self.L,x)-self.centers
        return np.linalg.solve(self.L,(x-self.X)[...,None])[...,0]
    def scores(self,x,bits=None):
        y=self._offsets(x)
        coords=np.minimum(np.abs(y),1.)**2
        if bits is not None:
            if not isinstance(bits,int) or not 1<=bits<=48: raise ValueError("use 1 to 48 bits")
            M=1<<bits
            coords=np.rint(M*coords)/M
        return np.maximum(0.,1-coords.sum(axis=1))**2
    def mean(self,x,bits=None):
        return float(self.p@self.scores(x,bits))
    def logpdf(self,x):
        a=self.mean(x)
        return self.logscale+log(a) if a>0 else -np.inf
    def pdf(self,x):
        return float(np.exp(self.logpdf(x)))
    def return_measurement(self,x,attempts,eta=1.,bits=None,seed=0):
        """Classically emulate the binary return distribution. No lost row is deleted.
        eta is the calibrated probability of registering a real return. No dark counts.
        Outputs in normalized units. Multiply by exp(logscale) for density.
        """
        if not (0<eta<=1) or not isinstance(attempts,int) or attempts<1: raise ValueError("invalid attempts or efficiency")
        rng=np.random.default_rng(seed)
        probs=self.scores(x,bits)
        labels=rng.choice(self.n,size=attempts,p=self.p)
        local=probs[labels]
        hits=(rng.random(attempts)<local)&(rng.random(attempts)<eta)
        return dict(estimate=hits.mean()/eta,direct_rows=local.mean(),hits=int(hits.sum()),attempts=attempts)
    def shift_emulator(self,x,attempts,bits=12,eta=1.,seed=0):
        """Same finite detector as the entangled shifts using two uniform integers.
        No FFT or quantum state is needed. Every attempted shot has a score.
        """
        if not (0<eta<=1) or not isinstance(attempts,int) or attempts<1: raise ValueError("invalid attempts or efficiency")
        if not isinstance(bits,int) or not 1<=bits<=48: raise ValueError("use 1 to 48 bits")
        rng=np.random.default_rng(seed)
        M=1<<bits
        row=rng.choice(self.n,size=attempts,p=self.p)
        steps=np.rint(M*np.minimum(1.,np.abs(self._offsets(x)))**2).astype(np.int64)
        s=np.minimum(M,steps.sum(axis=1))[row]
        hit=np.all(rng.integers(0,M,(2,attempts))>=s,axis=0)&(rng.random(attempts)<eta)
        return dict(estimate=hit.mean()/eta,hits=int(hit.sum()),attempts=attempts)
    def sample(self,count,seed=0):
        """Classical simulator of the continuous position marginal."""
        rng=np.random.default_rng(seed)
        row=rng.choice(self.n,size=count,p=self.w)
        u=rng.normal(size=(count,self.d))
        u/=np.linalg.norm(u,axis=1,keepdims=True)
        u*=np.sqrt(rng.beta(self.d/2,3,size=(count,1)))
        y=u@self.L.T if self.common else (self.L[row]@u[...,None])[...,0]
        return self.X[row]+y

if __name__=='__main__':
    data=np.array([[0.,0.],[.4,.1],[1.,.3],[-.5,.1]])
    model=Droplet(data,[[1.,.4],[.4,.7]],weights=[2,1,2,1])
    x=[.1,.2]
    print('Fitted density',model.pdf(x),'scale',np.exp(model.logscale))
    print('Normalized',model.mean(x),'digital',model.mean(x,bits=12))
    print('Readout in normalized units',model.return_measurement(x,20000,eta=.9,bits=12))
    print('Two-integer simulator',model.shift_emulator(x,20000,eta=.9,bits=12))
    print('Three draws from fitted density')
    print(model.sample(3))
