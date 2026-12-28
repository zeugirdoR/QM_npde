"""Adaptive spectral estimator acting directly on empirical cell masses.

All model choices use the same 75/25 split and log-score floor as baselines.py.
The selected rule is rerun on the full counts. No square-root amplitudes enter.
"""
from math import sqrt
import numpy as np
from scipy.fft import fftn, ifftn, dctn, idctn
from scipy.ndimage import gaussian_filter
from roots import validation_loss


def _normalize(x):
    p = np.maximum(x.real.ravel(), 0.)
    return p / p.sum()


def _path(g, counts, selected=None):
    """Yield (rule, estimated mass vector) pairs or just the requested rule."""
    N = counts.sum()
    p = counts.reshape((g.B,) * g.d) / N
    if selected is None or selected[0] == 'constant':
        yield ('constant',), np.full(g.M, 1. / g.M)
    if selected is None or selected[0] == 'empirical':
        yield ('empirical',), p.ravel()
    # Orthonormal transforms. Each nonconstant coefficient has variance
    # 1/(N*M) under a uniform grid. This scale is a tuning reference only.
    noise = 1. / sqrt(N * g.M)
    for basis, forward, inverse in [('fourier', fftn, ifftn), ('cosine', dctn, idctn)]:
        if selected is not None and selected[0] != basis:
            continue
        w = forward(p, norm='ortho')
        energy = np.abs(w)**2
        for cutoff in (1., 1.75, 2.25, 2.75, 3.25, 4., 5., 7., 10.):
            if selected is not None and selected[1] != cutoff:
                continue
            t2 = (cutoff * noise)**2
            for method in ('hard', 'garrote'):
                key = (basis, cutoff, method)
                if selected is not None and key != selected:
                    continue
                if method == 'hard':
                    z = np.where(energy >= t2, w, 0.)
                else:
                    z = w * np.maximum(0., 1. - t2 / np.maximum(energy, t2))
                z.flat[0] = w.flat[0]
                yield key, _normalize(inverse(z, norm='ortho'))
    # Smooth alternatives are part of the same validation search.
    if selected is None or selected[0] == 'gaussian':
        for mode in ('reflect', 'wrap'):
            for width in (.3, .4, .5, .625, .75, 1., 1.5, 2.):
                key = ('gaussian', mode, width)
                if selected is None or selected == key:
                    yield key, _normalize(gaussian_filter(p, width, mode=mode))


def fit(g, X, return_rule=False):
    """Return normalized cell probabilities. Optional diagnostics include the selected rule."""
    tr, va, full = g.split(X)
    key, _ = min(_path(g, tr), key=lambda item: validation_loss(item[1], va))
    _, result = next(_path(g, full, key))
    return (result, key) if return_rule else result
