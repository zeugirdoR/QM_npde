"""OpenQASM 2 synthesis of the strict nested commutator.

One flag holds a spectral mask for all four rotations of a local loop.
Uncompute it before the next frame change. The records, when requested,
are fresh discarded qubits. Every output address contributes.
"""
import numpy as np
import base
import chip


def ops(f, t, orient=1, record='none'):
    """Return the elementary gates up to, but excluding, terminal readout."""
    if record not in ('none', 'all', 'block'):
        raise ValueError("Use record='none', 'all' or 'block'")
    if orient not in (-1, 1) or not np.isfinite(t):
        raise ValueError("Require orientation +/-1 and a finite pulse angle")
    g = f.g
    m, d, b = g.m, g.d, g.bits
    if d < 2 or b < 1:
        raise ValueError('Require at least two positive-resolution variables')
    addr = list(range(m))
    flag = m + d
    env = flag + 1
    seq = chip.load(addr, f.s**2)
    walsh = [('h', x) for x in addr]
    fft = []
    for k in range(d):
        fft += base.inverse(base.qft(addr[k*b:(k+1)*b]))
    steps = f.spec(t, kind='strict', orient=orient)
    if not steps or len(steps) % 4:
        raise ValueError('Expected nonempty groups of four strict writes')
    # A mask and its inverse occur twice per edge. Reuse the same gate list.
    cache = {}
    for start in range(0, len(steps), 4):
        group = steps[start:start+4]
        frame, mask, i, _, _ = group[0]
        j = (i + 1) % d
        u, v = m + i, m + j
        key = (frame, i, id(mask))
        if key not in cache:
            if frame == 'W':
                basis = walsh
            elif frame == 'S':
                basis = [('cx', j*b+b-1, i*b)] + fft
            elif frame == 'F':
                basis = fft
            else:
                raise ValueError('Unknown spectral frame')
            # R_y(pi)|0> = |1>. Keep the flag even for empty masks.
            prep = basis + chip.mux('ry', flag, addr, np.pi*np.asarray(mask))
            cache[key] = prep, base.inverse(prep)
        prepare, erase = cache[key]
        seq += prepare
        for n, (name, other, k, axis, a) in enumerate(group, start):
            if name != frame or k != i or axis not in ('X', 'Z') or (
                    other is not mask and not np.array_equal(other, mask)):
                raise ValueError('Each quartet must share one projector and edge')
            # Conjugate a flag-controlled R_y(2a) by the memory parity gates.
            wrap = ([('h', v)] if axis == 'X' else []) + [('cx', v, u)]
            seq += wrap + [('ry', a, u), ('cx', flag, u),
                           ('ry', -a, u), ('cx', flag, u)] + wrap[::-1]
            if record == 'all' and n + 1 < len(steps):
                seq.append(('cx', u, env))
                env += 1
        if record == 'block' and start + 4 < len(steps):
            seq += [('cx', u, env), ('cx', v, env+1)]
            env += 2
        seq += erase
    return seq


def compile_circuit(f, t, orient=1, record='none'):
    """Return OpenQASM 2 text and the premeasurement gate inventory."""
    gates = ops(f, t, orient, record)
    return chip.export(gates, f.g.m), gates
