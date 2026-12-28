"""Predict a label or real-valued outcome using a conditional kernel estimate.
The response is the last column of a joint KDE for regression and a discrete
label for classification. Measurements are standardized on the fitting fold.
Rows with no support get an explicitly flagged training mean / prior.
"""
import numpy as np
from scipy.spatial.distance import cdist

def design(X, y, test, categorical, correlation):
    X, test = np.asarray(X, float), np.asarray(test, float)
    if not (X.ndim == test.ndim == 2 and X.shape[1] == test.shape[1]
            and X.shape[0] >= 2 and len(y) == X.shape[0]
            and np.isfinite(X).all() and np.isfinite(test).all()):
        raise ValueError("Use complete training and query matrices with matching columns")
    if not 0 <= correlation < 1:
        raise ValueError("Covariance mixing fraction must be in [0,1)")
    mu = X.mean(0)
    std = X.std(0, ddof=1)
    std[std == 0] = 1
    x, z = (X-mu)/std, (test-mu)/std
    p = x.shape[1]
    cov = (1-correlation)*np.eye(p)+correlation*(x.T@x)/(len(x)-1)
    L = np.linalg.cholesky(cov)
    r2 = cdist(np.linalg.solve(L,z.T).T, np.linalg.solve(L,x.T).T, 'sqeuclidean')
    if categorical:
        levels, yi = np.unique(y, return_inverse=True)
        response = np.eye(len(levels))[yi.ravel()]
        return r2, response, 0., response.mean(0), p, levels
    y = np.asarray(y, float)
    if not np.isfinite(y).all():
        raise ValueError("Use complete numeric outcomes")
    slope = np.linalg.solve(cov,correlation*(x.T@(y-y.mean()))/(len(x)-1))
    return r2, y-x@slope, z@slope, y.mean(), p+1, None

def evaluate(data, family, bandwidth):
    """Return (predictions, indicator of fallback). Scale is the kernel SD."""
    r2, response, shift, prior, d, levels = data
    if not (np.isfinite(bandwidth) and bandwidth>0):
        raise ValueError("Positive finite bandwidth required")
    if family == 'Gaussian':
        w = np.exp(-.5*(r2-r2.min(axis=1,keepdims=True))/bandwidth**2)
    else:
        power = {'Droplet':2, 'Epanechnikov':1}[family]
        s = np.maximum(0, 1-r2/((d+2*power+2)*bandwidth**2))
        w = s**(power + (0.5 if levels is None else 0))
    total = w.sum(axis=1)
    empty = total == 0
    w /= np.where(empty, 1., total)[:,None]
    pred = w@response + shift
    pred[empty] = prior
    return pred, empty

def predict(X, y, test, *, categorical=False, bandwidth=0.6,
            correlation=0., family="Droplet"):
    """Return predictions, sorted class names (or None), and fallback mask."""
    if np.asarray(y).ndim != 1:
        raise ValueError("Give a single outcome vector")
    data = design(X, y, test, categorical, correlation)
    pred, empty = evaluate(data, family, bandwidth)
    return pred, data[-1], empty
