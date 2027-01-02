"""Blind Q2b replication. No network calls, source angles, truth labels or source seeds.

Counts use little-endian bit labels. The first-stage correction matches the
leave-one-source-out fit_deconv in the retrospective 24-source Q2b audit.
"""
import numpy as np
import adaptive_magnifier as am

_BITS = (np.arange(8)[:,None] >> np.arange(3)) & 1


def _counts(x, n, shots):
    x = np.asarray(x)
    if (x.shape != (n,4,8) or not np.all(np.isfinite(x)) or np.any(x < 0)
            or np.any(x != np.floor(x)) or np.any(x.sum(axis=-1) != shots)):
        raise ValueError(f"Expected {n} × 4 × 8 nonnegative integer counts, {shots} per line")
    return x.astype(np.int64, copy=False)


def _angles(y, pooled, edge):
    p = (y / y.sum() - (1.0-pooled)/8.0)/pooled
    if np.min(p) <= 0:
        return None
    u = p @ _BITS
    alpha = 2*np.arcsin(np.sqrt(np.clip(u,0,1)))
    theta = 0.0
    if edge is not None:
        i,j = edge
        # Pair table order is (i,j) = (0,0), (1,0), (0,1), (1,1).
        # The control j sets the target angle to alpha_i +/- 2 theta.
        pair = np.bincount(_BITS[:,i]+2*_BITS[:,j], weights=p)
        b0,b1 = 2*np.arctan2(np.sqrt(pair[1::2]),np.sqrt(pair[::2]))
        alpha[i] = (b0+b1)/2
        theta = (b0-b1)/4
    return alpha.tolist(), float(theta)


def pilot(x):
    """N >= 2. Fit each edge independently, then pool visibility across the other N-1 fits.

    If the deconvolution crosses zero, keep the individual fit on that row,
    retaining the pooled visibility diagnostic and explicitly marking fallback.
    Incorrect counts constitute a data-integrity error, not a reason to filter rows.
    """
    n = len(x)
    if n < 2:
        raise ValueError("leave-one-out visibility requires at least two sources")
    y = _counts(x,n,750).sum(axis=1)
    individual = [am.fit_structure_from_counts(r, fit_visibility=True) for r in y]
    vis = np.array([f['vis'] for f in individual])
    pool = (vis.sum()-vis)/(n-1)
    fits = []
    for r,f,v in zip(y,individual,pool,strict=True):
        original = dict(edge=f['edge_name'],alpha=list(f['alpha']),theta=float(f['theta']),
                        vis=float(f['vis']),bic=float(f['bic']))
        adjusted = _angles(r,v,f['edge'])
        fallback = adjusted is None
        alpha,theta = (original['alpha'],original['theta']) if fallback else adjusted
        flags = []
        if fallback:
            flags.append('nonpositive_deconvolution_used_individual')
        if f['vis'] <= 0.7000001 or f['vis'] >= 0.9999999:
            flags.append('individual_visibility_at_bound')
        fits.append(dict(edge=original['edge'],alpha=alpha,theta=theta,
                         vis=float(v),vis_individual=original['vis'],bic=original['bic'],
                         fallback=fallback,flags=flags,individual=original))
    return fits


def decode(fits,C):
    """Original Q2b balanced m=3 decoding and projection, using the actual fitted V."""
    n = len(fits)
    counts = {key:_counts(C[key],n,shots) for key,shots in
              [('flat+',1000),('bare+',125),('flat-',1000),('bare-',125)]}
    out = []
    for r,f in enumerate(fits):
        z = am.decode_balanced_stage2(*(counts[k][r] for k in
                                      ('flat+','bare+','flat-','bare-')),m=3)
        F = float(z['F_mean'])
        q = am.reconstruct_and_project(am.parse_edge_name(f['edge']), f['alpha'],
                                       float(f['theta']),z['d_balanced'],
                                       n_eff=2*am.N_FLAT_HALF*9.0*(F**2))
        out.append({
            **{k:np.asarray(z[k]).tolist() for k in
               ('d_balanced','d_ordinary','d_swapped','F_plus_sets','F_minus_sets')},
            **{k:float(z[k]) for k in ('F_plus','F_minus','F_mean')},
            'psi_nonparam':q['psi_nonparam'].tolist(),
            'psi_projected':q['psi_projected'].tolist(),
            'edge_name':q['edge_name'],'alpha':list(q['alpha']),'theta':float(q['theta'])})
    return out
