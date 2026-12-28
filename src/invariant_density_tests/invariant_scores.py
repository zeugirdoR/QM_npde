"""Reusable validation scores for normalized density estimators.

Use samples from the equal mixture of the *true* and fitted laws. Both must
have evaluable densities on a common measure. The method is bounded and
requires neither a spatial grid nor knowledge of a minimax bound. To draw
the mixture, sample the two sources with equal probability for each point.
Estimation errors returned here are conditional on a fitted model. Repeat
over independent training data and paired test problems to study generalization.
"""
import numpy as np

def mixture_scores(logp,logq):
    """Return mean and iid Monte Carlo SE with columns squared Hellinger, TV.
    logp and logq are log density values at the SAME iid mixture points.
    Zero density on one side is allowed. The mixture excludes double zeros.
    """
    a,b=np.asarray(logp,float),np.asarray(logq,float)
    if a.shape!=b.shape or a.ndim!=1 or len(a)<2:
        raise ValueError('Use two matching vectors of length >=2.')
    total=np.logaddexp(a,b)
    if not np.isfinite(total).all():
        raise ValueError('Need finite positive mixture density at each sample.')
    r=np.exp(.5*(a-total))
    t=np.exp(.5*(b-total))
    values=np.column_stack(((r-t)**2,abs(r-t)*(r+t)))
    return values.mean(0), values.std(0,ddof=1)/np.sqrt(len(a))

def heldout_log_gain(log_classical,log_quantum):
    """If the truth is unknown, use identical untouched iid test rows.
    A positive value favors the quantum density. This measures a difference
    of KL risks, not TV or Hellinger. Require finite normalized predictions.
    """
    a,b=np.asarray(log_classical,float),np.asarray(log_quantum,float)
    if a.shape!=b.shape or a.ndim!=1 or len(a)<2:
        raise ValueError('Use two matching vectors of length >=2.')
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError('Report zero-support failures explicitly, including infinite log loss.')
    gap=b-a
    return gap.mean(), gap.std(ddof=1)/np.sqrt(len(gap))

def check():
    # Under a common piecewise-linear invertible change of coordinates,
    # integrated squared error reverses ranking. Hellinger and TV stay fixed.
    j=np.array([.2,.2,1.8,1.8])
    for q in [np.array([1.1,.9,1,1]),np.array([1,1,1.2,.8])]:
        p=np.ones(4)
        def scores(p,q,width):
            return np.array([width@((p-q)**2),.5*(width@((np.sqrt(p)-np.sqrt(q))**2)),.5*(width@abs(p-q))])
        original=scores(p,q,np.ones(4)/4)
        changed=scores(p/j,q/j,j/4)
        assert np.allclose(original[1:],changed[1:])
        print('ISE, squared Hellinger, TV. Original then transformed',original,changed)
        # Exact mixture-frequency test using integer multiplicities.
        rows=np.repeat(np.arange(4),np.rint(10*(p+q)).astype(int))
        est,_=mixture_scores(np.log(p[rows]),np.log(q[rows]))
        assert np.allclose(est,original[1:])
    assert np.allclose(mixture_scores([0,-np.inf],[-np.inf,0])[0],[1,1])
    assert heldout_log_gain([-.3,-.5],[-.1,-.2])[0]==.25
    print('Invariant score checks passed.')
if __name__=='__main__':check()
