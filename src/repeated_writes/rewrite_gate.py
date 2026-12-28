"""OpenQASM 2 compiler for persistent memory writes in changing address bases.

Each (basis, mask, i, axis, a) applies exp(-i a P Y_i axis_{i+1}). A write
acting on a fixed memory word either leaves it unchanged or flips a fixed set
including i. Those alternatives have opposite i bits. Recording i therefore
separates them. By induction each prefix of the record determines the entire
memory word, starting at zero. Copying one bit between successive writes thus
gives exactly the full midpoint memory dephasing channel on reachable states.
Only the address is measured. There are no measurements inside the circuit.
"""
from operator import index
import numpy as np
import base
import chip


def ops(g, p, specs, dephase=False):
    """Use little-endian coordinates and memories. S is a shear then the FFT."""
    d, b, m, D = g.d, g.bits, g.m, g.M
    p = np.asarray(p)
    if d < 2 or b < 1:
        raise ValueError('Need at least two variables and one bit per coordinate')
    if (p.shape != (D,) or not np.isrealobj(p) or not np.isfinite(p).all()
            or p.min() < 0 or abs(p.sum()-1.) > 1.e-9):
        raise ValueError('Expected nonnegative normalized cell masses')
    addr = list(range(m))
    # base.qft uses a positive exponent. Invert to match numpy's forward FFT.
    fourier = []
    for j in range(d):
        fourier += base.inverse(base.qft(addr[j*b:(j+1)*b]))
    basis_ops = {'W': [('h', h) for h in addr], 'F': fourier, None: []}
    for i in range(d):
        j = (i+1) % d
        basis_ops['S', i] = [('cx', j*b+b-1, i*b)] + fourier
    steps = list(specs)
    active = None
    seq = chip.load(addr, p)
    for k, (basis, mask, i, axis, a) in enumerate(steps):
        i, a = index(i), float(a)
        if basis not in ('W', 'F', 'S') or axis not in ('X', 'Z', 'I'):
            raise ValueError('Expected basis W, F or S and axis X, Z or I')
        if not 0 <= i < d or not np.isfinite(a):
            raise ValueError('Invalid memory target or angle')
        mask = np.asarray(mask)
        if mask.shape != (D,) or not np.all((mask == 0) | (mask == 1)):
            raise ValueError('Expected a binary address mask of size g.M')
        frame = (basis, i) if basis == 'S' else basis
        if frame != active:
            seq += base.inverse(basis_ops[active]) + basis_ops[frame]
            active = frame
        u, v = m+i, m+(i+1) % d
        # CX(v,u) Y_u CX(v,u) = Y_u Z_v, and H_v Z_v H_v = X_v.
        wrap = [('h', v)] if axis == 'X' else []
        if axis != 'I':
            wrap.append(('cx', v, u))
        seq += wrap + chip.mux('ry', u, addr, 2*a*mask) + base.inverse(wrap)
        if dephase and k+1 < len(steps):
            seq.append(('cx', u, m+d+k))
    return seq + base.inverse(basis_ops[active])


def compile_circuit(g, p, specs, dephase=False):
    """Return the OpenQASM 2 program and the list of premeasurement gates."""
    gates = ops(g, p, specs, dephase)
    return chip.export(gates, g.m), gates
