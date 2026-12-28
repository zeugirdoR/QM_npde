"""Walsh interference circuits. All address outcomes are used, and memory is traced out."""
from math import pi
from operator import index
import numpy as np
import chip


def _pulse(mask, target, angle):
    """A parity-controlled Ry(angle), with no helper wire.
    
    If the parity is one, the pair of X gates changes the sign of the
    second half angle. If zero, the two half angles cancel.
    """
    flips = [('cx', j, target) for j in range(mask.bit_length()) if mask & (1 << j)]
    return [('ry', angle/2, target)] + flips + [('ry', -angle/2, target)] + flips[::-1]


def ops(p, shifts, theta=None, mode='coherent'):
    """Return elementary gates for a vector of cell masses and integer XOR masks.

    Address bits are least significant. Each generator consumes one memory bit.
    In dephased mode another initially clean bit per generator records that
    memory midway through the circuit. Nothing is measured during the pulses.
    """
    if mode not in ('coherent', 'dephased', 'one'):
        raise ValueError('Unknown interference mode')
    p = np.asarray(p)
    D = p.size
    if p.ndim != 1 or D < 2 or D & (D-1) or not np.isrealobj(p):
        raise ValueError('Use a real 1D array of length 2**m with m >= 1')
    p = np.asarray(p, dtype=float)
    if not np.all(np.isfinite(p)) or p.min() < 0 or abs(p.sum()-1.) > 1.e-9:
        raise ValueError('Expected nonnegative unit-sum masses')
    masks = [index(h) for h in shifts]
    if any(h < 0 or h >= D for h in masks):
        raise ValueError('Shift out of range')
    n = len(masks)
    ang = np.full(n, pi/2) if theta is None else np.asarray(theta)
    if ang.shape != (n,) or not np.isrealobj(ang) or not np.isfinite(ang).all():
        raise ValueError('Use one finite real angle per mask')
    m = D.bit_length()-1
    wires = list(range(m))
    basis = [('h', j) for j in wires]
    seq = chip.load(wires, p) + basis
    pulses = []
    for i, (mask, angle) in enumerate(zip(masks, ang)):
        pulses += _pulse(mask, m+i, float(angle) * (2 if mode == 'one' else 1))
    seq += pulses
    if mode == 'dephased':
        seq += [('cx', m+i, m+n+i) for i in range(n)]
    if mode != 'one':
        seq += pulses
    return seq + basis


def qasm(p, shifts, theta=None, mode='coherent'):
    """OpenQASM 2, measuring only the m low address bits."""
    return chip.export(ops(p, shifts, theta, mode), len(p).bit_length()-1)
