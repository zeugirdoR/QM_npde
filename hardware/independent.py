"""Exact seven-wire CPU controls for the frozen 256-row coherent Droplet rule.

Basis indices have wire zero on the right. Both controls return expected Z
measurements before any finite-shot noise or nonlinear density decoding.
"""

import numpy as np


# The coherent rule in encoding/three_sample/tri_policy.json, sample size 256.
_G, _D, _SWEEPS = 0.12, 0.74, 3
_EDGES = tuple(
    (i, i + jump)
    for jump in (1, 2, 4)
    for i in range(7 - jump)
    if not i & jump
)
_BITS = (np.arange(128)[:, None] >> np.arange(7)) & 1
_Z = (1 - 2 * _BITS).astype(float).T.copy()


def _odd_indices(i, j):
    """Pair every |01> with its |10> partner at fixed spectator bits."""
    first = np.flatnonzero((_BITS[:, i] == 1) & (_BITS[:, j] == 0))
    return np.stack((first, first ^ ((1 << i) | (1 << j))))


_PAIRS = tuple(_odd_indices(i, j) for i, j in _EDGES)
# exp[-i (g XX + g YY + d ZZ)/2], dropping the global exp(-i d/2).
_C, _S = np.cos(_G), -1j * np.sin(_G)
_ODD = np.exp(1j * _D) * np.array([[_C, _S], [_S, _C]])


def _mixing_matrix():
    # Full, independent random Z masks before each disjoint layer remove
    # off-diagonal terms on average. Each edge then swaps with probability
    # sin(g)^2. First moments close even when the bits are correlated.
    mix = np.eye(7)
    t = np.sin(_G) ** 2
    for i, j in _EDGES * _SWEEPS:
        delta = t * (mix[j] - mix[i])
        mix[i] += delta
        mix[j] -= delta
    return mix


_MIX = _mixing_matrix()


def means(z, phase, dephased=False):
    """Return seven exact Z means in wire order for coherent or masked gates."""
    z = np.asarray(z, dtype=float)
    phase = np.asarray(phase, dtype=float)
    if z.shape != (7,) or phase.shape != (7,):
        raise ValueError("Supply seven initial Z means and seven phases")
    if not (np.isfinite(z).all() and np.isfinite(phase).all()) or (abs(z) > 1).any():
        raise ValueError("Z means must lie in [-1, 1] and phases must be finite")
    if dephased:
        return _MIX @ z

    zero = np.sqrt((1 + z) / 2)
    one = np.sqrt((1 - z) / 2) * np.exp(1j * phase)
    psi = np.prod(np.where(_BITS, one, zero), axis=1)
    for pair in _PAIRS * _SWEEPS:
        psi[pair] = _ODD @ psi[pair]
    return _Z @ (abs(psi) ** 2)
