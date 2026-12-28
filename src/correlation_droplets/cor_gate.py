"""OpenQASM 2 compiler for coherent Walsh correlations with growing offsets.

The three measured words (little-endian) are packed as a + D*b + D**2*c.
Every word gives a cell via decode(word, m). There are no discarded outcomes.
"""
import numpy as np
import chip


def decode(word, m):
    """Map packed integer word(s) from three m-bit registers to the XOR address."""
    return (word ^ (word >> m) ^ (word >> (2*m))) & ((1 << m) - 1)


def _load(w, c):
    # Prepare signed components in pairs, using the last rotation for their signs.
    pairs = c.reshape(-1, 2)
    prefix = chip.load(w[1:], np.sum(pairs*pairs, axis=1))
    angles = 2*np.arctan2(pairs[:, 1], pairs[:, 0])
    return prefix + chip.mux('ry', w[0], w[1:], angles)


def ops(c, l, p, specs, full=False):
    """Return gates on 3*m wires for a real normalized input and l offset bits.

    specs contains (i, delta, theta) triples with theta[k] in radians.
    Each rotation acts from (k, r_i=0) toward (k XOR delta, r_i=1).
    Setting full=True explicitly writes the physical encoding before and after
    each interaction. Otherwise adjacent inverse linear maps cancel.
    """
    c = np.asarray(c)
    m = c.size.bit_length() - 1
    if (not np.isrealobj(c) or c.ndim != 1 or m < 1 or c.size != (1 << m)
            or not np.isclose(np.linalg.norm(c), 1., rtol=0, atol=1.e-10)):
        raise ValueError('Expected a normalized real vector of length 2**m, m>=1')
    if not 0 <= l <= m or not 0. <= p <= 1.:
        raise ValueError('Offset count or probability outside its range')
    A = list(range(m))
    B = list(range(m, 2*m))
    C = list(range(2*m, 3*m))
    out = _load(A, c.astype(float))
    out += [('ry', 2*np.arcsin(np.sqrt(p)), j) for j in B[:l]]
    # On the active subspace E maps (k,r,0) to (k,k XOR r,k XOR rotl(r,1)).
    # C must receive the rotated offset before B receives k.
    E = [('cx', B[j], C[(j+1) % m]) for j in range(l)]
    E += [('cx', A[j], x[j]) for x in (B, C) for j in range(m)]
    if full:
        out += E
    for i, delta, angles in specs:
        theta = np.asarray(angles)
        if (not 0 <= i < l or not 0 <= delta < c.size
                or theta.shape != c.shape or not np.isrealobj(theta)
                or not np.isfinite(theta).all()):
            raise ValueError('Invalid offset, XOR mask or angle table')
        # Pair the two endpoints by mapping each to the same control address k.
        align = [('cx', B[i], A[j]) for j in range(m) if (delta >> j) & 1]
        pulse = align + chip.mux('ry', B[i], A, 2*theta) + align[::-1]
        if full:
            out += E[::-1] + pulse + E
        else:
            out += pulse
    if not full:
        out += E
    return out + [('h', j) for j in A+B+C]


def qasm(c, l, p, specs, full=False):
    """Serialize all preparation, rotations, encoding, readout and measurements."""
    return chip.export(ops(c, l, p, specs, full), 3*(np.size(c).bit_length()-1))
