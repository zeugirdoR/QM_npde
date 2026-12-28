"""OpenQASM 2 for a Walsh address and a ring of interacting memory Droplets.

Wires are little-endian within each register. Only the address is measured.
The optional environment records the memory once, between the two sweeps.
"""
from operator import index
import numpy as np
import base
import chip


def _sweep(mem, t, axis):
    """Apply exp(-i t Y_i axis_{i+1}) for i increasing modulo M."""
    seq = []
    for i, u in enumerate(mem):
        v = mem[(i + 1) % len(mem)]
        # CX(v,u) Y_u CX(v,u) = Y_u Z_v. H_v converts Z_v to X_v.
        h = [('h', v)] if axis == 'X' else []
        seq += h + [('cx', v, u), ('ry', 2*t, u), ('cx', v, u)] + h
    return seq


def _check(p, labels, M, a, t):
    p, r, M = np.asarray(p), np.asarray(labels), index(M)
    m = p.size.bit_length() - 1
    if (m < 1 or p.shape != (1 << m,) or not np.isrealobj(p)
            or not np.isfinite(p).all() or p.min() < 0 or abs(p.sum()-1) > 1.e-9):
        raise ValueError('Expected a nonnegative normalized vector of length 2**m')
    if (M < 2 or r.shape != p.shape or r.dtype.kind not in 'iu'
            or int(r.min()) < 0 or int(r.max()) >= 1 << M):
        raise ValueError('Expected M >= 2 and an M-bit integer label per address')
    a, t = float(a), float(t)
    if not np.isfinite([a, t]).all():
        raise ValueError('Use finite rotation angles')
    return p, r, M, a, t, m


def memory_ops(p, labels, M, a, t, reverse=False, dephase=False):
    """Return gate tuples, with r_i(k) given by bit i of labels[k]."""
    p, r, M, a, t, m = _check(p, labels, M, a, t)
    addr, mem = list(range(m)), list(range(m, m+M))
    walsh = [('h', u) for u in addr]
    write = []
    for i, u in enumerate(mem):
        write += chip.mux('ry', u, addr, (2*a)*((r >> i) & 1))
    first, last = 'ZX' if reverse else 'XZ'
    seq = chip.load(addr, p) + walsh + write + _sweep(mem, t, first)
    if dephase:
        seq += [('cx', u, u+M) for u in mem]
    seq += _sweep(mem, t, last) + base.inverse(write) + walsh
    return seq


def compile_memory(p, labels, M, a, t, reverse=False, dephase=False):
    """Return (OpenQASM 2 text, elementary gates before terminal measurement)."""
    seq = memory_ops(p, labels, M, a, t, reverse, dephase)
    return chip.export(seq, len(p).bit_length()-1), seq


def optimized_ops(p, labels, M, a, t, reverse=False, dephase=False):
    """Factor a common instability flag out of M variable-support writes.

    Bit i of each nonzero label must equal the nonzero test on address
    block i (b consecutive bits, counted from the least significant end).
    One flag wire lies above the memory and any environment wires. It is
    uncomputed before the final Walsh transform, independently of the echo.
    """
    p, r, M, a, t, m = _check(p, labels, M, a, t)
    if m % M:
        raise ValueError('Expected an equal number of bits on each coordinate')
    b, addr, mem = m//M, list(range(m)), list(range(m, m+M))
    flag = m + M + (M if dephase else 0)
    F = r != 0
    k = np.arange(len(r))
    for i in range(M):
        active = ((k >> (b*i)) & ((1 << b)-1)) != 0
        if not np.array_equal(F & active, (r >> i) & 1):
            raise ValueError('Each label must be zero or the full support pattern')
    walsh = [('h', u) for u in addr]
    write = chip.mux('ry', flag, addr, np.pi*F)
    # The flag is the high control bit. Only flag=1 and block!=0 rotates.
    table = np.zeros(2 << b)
    table[(1 << b)+1:] = 2*a
    for i, u in enumerate(mem):
        write += chip.mux('ry', u, addr[b*i:b*(i+1)]+[flag], table)
    first, last = 'ZX' if reverse else 'XZ'
    seq = chip.load(addr, p) + walsh + write + _sweep(mem, t, first)
    if dephase:
        seq += [('cx', u, u+M) for u in mem]
    return seq + _sweep(mem, t, last) + base.inverse(write) + walsh


def compile_optimized(p, labels, M, a, t, reverse=False, dephase=False):
    """Return (OpenQASM 2 text, premeasurement gates) for factored writes."""
    seq = optimized_ops(p, labels, M, a, t, reverse, dephase)
    return chip.export(seq, len(p).bit_length()-1), seq
