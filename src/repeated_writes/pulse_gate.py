"""OpenQASM 2 compiler for data-dependent Walsh and cyclic Fourier projectors.

An angle a in specs denotes exp(-i a Y) on selected modes of the shared marker.
For Q the axis is Y cos(tilt) + Z sin(tilt). All recorded environments are traced
out. Classical bits are only the low little-endian address, with no shot rejected.
"""
from operator import index
import numpy as np
import base
import chip


def ops(g, p, wp, fq, specs, tilt=0., dephase=()):
    """Return elementary gate tuples. Dephasing indices are 1-based pulse ends."""
    D, m = g.M, g.m
    if m < 1 or g.bits < 1 or g.d < 1:
        raise ValueError('Use a positive-dimensional binary grid')
    p = np.asarray(p)
    if (p.shape != (D,) or not np.isrealobj(p) or not np.isfinite(p).all()
            or p.min() < 0 or abs(p.sum() - 1.) > 1.e-9):
        raise ValueError('Expected unit-sum nonnegative finite masses')
    masks = {}
    for name, x in [('P', wp), ('Q', fq)]:
        x = np.asarray(x)
        if x.shape != (D,) or not np.all((x == 0) | (x == 1)):
            raise ValueError('Each frequency mask must be a length-D binary vector')
        masks[name] = x.astype(float)
    specs = list(specs)
    points = tuple(index(i) for i in dephase)
    if (len(set(points)) != len(points) or
            any(i < 1 or i > len(specs) for i in points)):
        raise ValueError('Provide distinct dephasing positions from 1 to the pulse count')
    points = set(points)
    tilt = float(tilt)
    if not np.isfinite(tilt):
        raise ValueError('Use a finite tilt')
    wires = list(range(m))
    marker = m
    env = m + 1
    seq = chip.load(wires, p)
    basis = {'P': [('h', j) for j in wires], 'Q': []}
    for j in range(g.d):
        basis['Q'] += base.qft(wires[j*g.bits:(j+1)*g.bits])
    # H u1(t) H = exp(i t/2) Rx(t). The inverse cancels the scalar phase.
    axis = [('h', marker), ('u1', tilt, marker), ('h', marker)] if tilt else []
    for i, (name, a) in enumerate(specs, 1):
        a = float(a)
        if name not in masks or not np.isfinite(a):
            raise ValueError('A pulse must be P or Q with a finite angle')
        B = basis[name]
        turn = axis if name == 'Q' else []
        seq += B + base.inverse(turn)
        seq += chip.mux('ry', marker, wires, (2*a)*masks[name])
        seq += turn + base.inverse(B)
        if i in points:
            seq.append(('cx', marker, env))
            env += 1
    if not specs:
        seq.append(('ry', 0., marker))
    return seq


def qasm(g, p, wp, fq, specs, tilt=0., dephase=()):
    return chip.export(ops(g, p, wp, fq, specs, tilt, dephase), g.m)
