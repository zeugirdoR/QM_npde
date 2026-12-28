"""Conditional inference, analytic gradients and split conformal prediction.
Requires the accompanying multivariate_droplet.py, NumPy and SciPy.
"""
from math import floor, log
import numpy as np
from scipy.special import betainc
from multivariate_droplet import Droplet as BaseDroplet


class OutsideSupport(ValueError):
    """The evidence has zero fitted density. No extrapolation was requested."""


class Droplet(BaseDroplet):
    def condition(self, given=None, categories=None):
        """Fix numeric and nominal columns by index in their respective matrices."""
        return Conditional(self, dict(given or {}), dict(categories or {}))

    def gradient(self, x, columns=None, categories=None, *, log_density=False):
        """Gradient in the listed continuous coordinates of the requested marginal."""
        cols = list(range(self.d)) if columns is None else list(columns)
        lw, logc, slack = self._weights(x, cols, categories)
        ok = np.isfinite(lw)
        if not ok.any():
            if log_density:
                raise OutsideSupport("Log density is undefined at zero density")
            return np.zeros(len(cols))
        if not cols:
            return np.zeros(0)
        a = 2+(self.d-len(cols))/2
        logsum = np.logaddexp.reduce(lw)
        offset = -logsum if log_density else logc-log(self.n)
        coefficients = np.exp(lw[ok]-np.log(slack[ok])+offset)
        z = self.X[ok][:,cols]-np.asarray(x)
        return 2*a*np.linalg.solve(self.S[np.ix_(cols,cols)],coefficients@z)


class Conditional:
    """Exact mixture conditional on a supported observation, in original units."""
    def __init__(self, model, given, categories):
        self.model = model
        self.given, self.categories = given, categories
        obs, vals = list(given), list(given.values())
        lw, logc, slack = model._weights(vals,obs,categories)
        idx = np.flatnonzero(np.isfinite(lw))
        if not len(idx):
            raise OutsideSupport("No fitted mass at this evidence")
        self.index = idx
        w = np.exp(lw[idx]-np.max(lw[idx]))
        self.weights = w/w.sum()
        self.effective_rows = float(1/(self.weights@self.weights))
        self.log_evidence = float(logc+np.logaddexp.reduce(lw)-log(model.n))
        self.free = free = [c for c in range(model.d) if c not in given]
        self.centers = model.X[idx][:,free].copy()
        self.slack = slack[idx]
        S = model.S[np.ix_(free,free)].copy()
        if obs and free:
            cross = model.S[np.ix_(obs,free)]
            gain = np.linalg.solve(model.S[np.ix_(obs,obs)],cross)
            self.centers += (np.asarray(vals)-model.X[idx][:,obs])@gain
            S -= cross.T@gain
        self.shape = (S+S.T)/2
        self.mean = self.weights@self.centers
        z = self.centers-self.mean
        self.cov = (z.T*self.weights)@z + (self.weights@self.slack)*self.shape/(len(free)+6)

    def probabilities(self, category):
        """Conditional probabilities of one nominal column in the C matrix."""
        m = self.model
        if not isinstance(category,(int,np.integer)) or not 0<=category<len(m.levels):
            raise ValueError('Unknown categorical column')
        levels = m.levels[category]
        if category in self.categories:
            return {str(c):float(str(self.categories[category])==c) for c in levels}
        labels = m.C[self.index,category]
        return {str(c):float((1-m.lam)*(self.weights@(labels==c))+m.lam/len(levels))
                for c in levels}

    def logpdf(self, values=None, categories=None):
        """Conditional joint log density of any subset of the remaining variables."""
        values, categories = dict(values or {}), dict(categories or {})
        if self.given.keys() & values.keys() or self.categories.keys() & categories.keys():
            raise ValueError("Target columns must be different from evidence columns")
        joint = {**self.given,**values}
        return self.model.logpdf(list(joint.values()),list(joint),{**self.categories,**categories})-self.log_evidence

    def _one(self, column):
        j = self.free.index(column)
        return self.centers[:,j], np.sqrt(self.slack*self.shape[j,j])

    def cdf(self, column, value):
        """Univariate conditional CDF, integrating out every other free variable."""
        if np.isnan(value):
            raise ValueError('Threshold cannot be NaN')
        loc, rad = self._one(column)
        b = (len(self.free)+5)/2
        t = np.clip(.5+.5*(value-loc)/rad,0,1)
        return float(np.clip(self.weights@betainc(b,b,t),0,1))

    def quantile(self, column, q):
        """Generalized inverse by bisection, taking the left edge of a plateau."""
        if not 0<=q<=1:
            raise ValueError('q must lie in [0,1]')
        loc, rad = self._one(column)
        lo,hi = np.min(loc-rad),np.max(loc+rad)
        if q in (0,1):
            return float(lo if q==0 else hi)
        for _ in range(80):
            mid = (lo+hi)/2
            if mid==lo or mid==hi:
                break
            if self.cdf(column,mid)<q:
                lo=mid
            else:
                hi=mid
        return float(hi)

    def sample(self, count, seed=None):
        return self.model.sample(count, self.given, self.categories, seed)


class PredictiveSet:
    """Split conformal superlevel set for a scalar last column Y given all X.
    Fit only on training rows. Use independent calibration examples once.
    The guarantee is marginal under exchangeability conditional on training.
    Region endpoints are for display. contains() uses the defining score.
    """
    def __init__(self, model, calibration, alpha=.1):
        rows=np.asarray(calibration,float)
        if not (rows.ndim==2 and len(rows) and rows.shape[1]==model.d and
                np.isfinite(rows).all() and 0<alpha<1):
            raise ValueError("Require complete calibration rows [X,Y] and alpha in (0,1)")
        self.model=model
        self.alpha=alpha
        self.k=floor((len(rows)+1)*alpha)
        scores=np.array([self.score(row[:-1],row[-1]) for row in rows])
        self.threshold=float(np.sort(scores)[self.k-1]) if self.k else 0.

    def _components(self,x):
        x=np.asarray(x,float)
        if x.shape!=(self.model.d-1,) or not np.isfinite(x).all():
            raise ValueError('Use all finite numeric predictors in their training order')
        try:
            c=self.model.condition(dict(enumerate(x)))
        except OutsideSupport:
            return np.empty(0),np.empty(0),np.empty(0)
        loc,rad=c._one(self.model.d-1)
        return loc,rad,c.weights*15/(16*rad)

    def score(self,x,y):
        if not np.isfinite(y):
            raise ValueError('Use a finite response')
        loc,rad,peak=self._components(x)
        return float(peak@np.maximum(0.,1-((y-loc)/rad)**2)**2)

    def contains(self,x,y):
        return self.score(x,y)>=self.threshold

    def ranges(self,x):
        """Recover intervals by solving a quartic on each support segment.
        Typical cost O(s^2) for s active rows. Floating-point endpoints are
        approximate. Isolated equalities may be numerically unresolved.
        """
        if self.threshold<=0:
            return [(-np.inf,np.inf)]
        loc,rad,peak=self._components(x)
        ends=np.unique(np.r_[loc-rad,loc+rad])
        ans=[]
        for left,right in zip(ends[:-1],ends[1:]):
            mid=(left+right)/2
            half=(right-left)/2
            mask=np.abs(mid-loc)<rad
            if not mask.any():
                continue
            u=(mid-loc[mask])/rad[mask]
            v=half/rad[mask]
            p=peak[mask]
            a,b,c=1-u*u,-2*u*v,-v*v
            # Center the polynomial in [-1,1] for numerical stability.
            coeff=np.array([p@(a*a)-self.threshold,p@(2*a*b),
                            p@(b*b+2*a*c),p@(2*b*c),p@(c*c)])
            roots=np.polynomial.polynomial.polyroots(coeff)
            roots=np.sort(roots.real[(abs(roots.imag)<1e-8)&(abs(roots.real)<1)])
            knots=np.r_[-1.,roots,1.]
            for l,r in zip(knots[:-1],knots[1:]):
                if np.polynomial.polynomial.polyval((l+r)/2,coeff)<0:
                    continue
                lo,hi=float(mid+half*l),float(mid+half*r)
                tol=32*np.finfo(float).eps*max(1.,abs(lo),abs(hi))
                if ans and lo<=ans[-1][1]+tol:
                    ans[-1]=(ans[-1][0],hi)
                else:
                    ans.append((lo,hi))
        return ans
