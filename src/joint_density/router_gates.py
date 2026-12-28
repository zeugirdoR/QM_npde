"""Both-memory Born readout, OpenQASM 2. The measured integer is a + D*b.

compile(g, s, mode, route) synthesizes a program with all data loads, scatterers,
terminal reflections, position transforms and optional Householder routing.
decode(g, z) accepts a scalar or vector of measured words. Every word maps to
one cell by componentwise modular addition, with no success condition.
"""
from collections import Counter
import re

import numpy as np

from base import inverse, conjunction, phase0, qft
import chip
import overlap as o


def mcx(controls, target, work):
    if not controls:
        return [('x', target)]
    if len(controls) == 1:
        return [('cx', controls[0], target)]
    pre, x = conjunction(controls[:-1], work)
    return pre + [('ccx', x, controls[-1], target)] + inverse(pre)


def increment(w, work):
    out = []
    for i in reversed(range(len(w))):
        out += mcx(w[:i], w[i], work)
    return out


def conditional(U, V, coin, pulse, work):
    op = [('h', coin)]
    for w in (U, V):
        if pulse == 'B':
            inc = increment(w, work)
            op += inc + [('cx', coin, w[0])] + inverse(inc)
        else:
            op += [('cx', coin, w[0 if pulse == 'A' else pulse])]
    return op + [('h', coin)]


def scatter(U, V, seq, work):
    enable, coin, aux = work, work+1, work+2
    # All matchings preserve equality. One flag suffices for the entire schedule.
    diff = [('cx', i, j) for i, j in zip(U,V)] + [('x', j) for j in V]
    start = [('x', enable)] + diff + mcx(V, enable, aux) + inverse(diff)
    ops = start.copy()
    for p, theta in seq:
        mark = conditional(U, V, coin, p, aux)
        ops += mark + [('cu1', -theta, enable, coin)] + inverse(mark)
    return ops + inverse(start)


def prepare(w, s):
    # A real loader. The very last conditional Y rotation supplies both signs
    # of each amplitude pair, with no separate diagonal phase table.
    amp = np.asarray(s, float).reshape(-1, 2)
    prob = np.sum(amp**2, axis=1)
    angles = 2*np.arctan2(amp[:,1], amp[:,0])
    return chip.load(w[1:], prob) + chip.mux('ry', w[0], w[1:], angles)


def router_vector(s):
    d = np.array(s, dtype=float, copy=True)
    d[0] += 1 if d[0] >= 0 else -1
    return d/np.linalg.norm(d)


def compile(g, s, mode='AB', route=True):
    """Return OpenQASM 2 text. The real spatial input is normalized on entry."""
    z = np.asarray(s)
    if z.size != g.M or not np.isrealobj(z) or not np.all(np.isfinite(z)):
        raise ValueError('Expected one finite real amplitude per grid cell')
    z = z.astype(float).ravel()
    norm = np.linalg.norm(z)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError('The input must have finite nonzero norm')
    s = z/norm
    U = list(range(g.m))
    V = list(range(g.m, 2*g.m))
    work = 2*g.m
    seq = o.sequence(mode, g.m)
    transforms = []
    loads = []
    for w in (U,V):
        F = []
        for j in range(g.d):
            F += qft(w[j*g.bits:(j+1)*g.bits])
        transforms.append(F)
        loads.append(prepare(w,s))
    # Rightmost F† cancels the terminal reload's F on each memory.
    if seq:
        ops = loads[0] + transforms[0] + loads[1] + transforms[1]
        ops += scatter(U,V,seq,work)
        for w, F, L in zip((U,V), transforms, loads):
            ops += inverse(F) + inverse(L) + phase0(w,np.pi,work) + L
    else:
        ops = loads[0] + loads[1]
    if route:
        C = prepare(V,router_vector(s))
        ops += inverse(C) + phase0(V,np.pi,work) + C
    return chip.export(ops, work)


def decode(g, z):
    """Add coordinates modulo B with no carry between grid axes."""
    z = np.asarray(z)
    if z.dtype.kind not in 'iu' or np.any(z < 0) or np.any(z >= g.M**2):
        raise ValueError('Expected a valid joint integer outcome')
    if z.ndim == 0:
        a, b = int(z) % g.M, int(z) // g.M
        x = 0
    else:
        # Explicit integer dtype prevents scalar promotion to floating point.
        z = z.astype(np.int64 if g.m < 32 else np.uint64, copy=False)
        a, b = z % g.M, z // g.M
        x = np.zeros_like(z)
    for j in range(g.d):
        s = g.bits*j
        x |= (((a >> s) + (b >> s)) & (g.B-1)) << s
    return x


def gatecounts(code):
    lines = code.splitlines()
    n, m = [int(re.search(r'\d+', row).group()) for row in lines[2:4]]
    counts = Counter(line.split('(')[0].split()[0] for line in lines[4:-m])
    return dict(wires=n, counts=dict(counts))


def dense(g, s, mode='AB', route=True):
    """Small-grid reference only. Return the complete amplitude matrix T[a,b]."""
    shape = (g.B,)*g.d
    v = np.fft.ifftn(s.reshape(shape), norm='ortho').ravel()
    M = o.direct(v,o.sequence(mode,g.m))
    W = np.fft.fftn(M.reshape(shape+shape),norm='ortho').reshape(g.M,g.M)
    if not route:
        return W
    d = router_vector(s)
    return W @ (np.eye(g.M)-2*np.outer(d,d))


def check():
    import device
    from roots import Grid
    rng = np.random.default_rng(681212)
    ntest = 0
    maxima = np.zeros(3)
    for g, kind in [(Grid(2,1),'positive'),(Grid(3,1),'signed'),
                    (Grid(2,2),'positive'),(Grid(2,2),'signed'),(Grid(2,2),'zero')]:
        D = g.M
        s = rng.normal(size=D)
        if kind == 'positive':
            s = abs(s)
        elif kind == 'zero':
            s[:3] = 0
        else:
            s[0] = -abs(s[0])
        s /= np.linalg.norm(s)
        ids = decode(g, np.arange(D*D))
        # Independent reference with componentwise array coordinates.
        coords = np.array(np.unravel_index(np.arange(D),(g.B,)*g.d)).T
        ij = (coords[:,None,:] + coords[None,:,:]) % g.B
        folded = np.ravel_multi_index(np.moveaxis(ij,2,0),(g.B,)*g.d)
        assert np.array_equal(ids,folded.T.ravel())
        d = router_vector(s)
        expected = np.zeros(D)
        expected[0] = -1 if s[0] >= 0 else 1
        assert np.max(abs(s-2*d*(d@s)-expected)) < 2e-14
        for mode in ('base','AB','weak','wide'):
            for route in (False,True):
                code = compile(g,s,mode,route)
                p, state = device.simulate(code)
                assert len(p) == D*D and max(state) < D*D
                psi = np.zeros(D*D,complex)
                for i,w in state.items():
                    psi[i] = w
                T = dense(g,s,mode,route)
                ideal = T.T.ravel()
                assert abs(np.linalg.norm(ideal)-1) < 1e-12
                phase = np.exp(1j*np.angle(np.vdot(ideal,psi)))
                q = np.bincount(ids,weights=p,minlength=D)
                target = np.bincount(folded.ravel(),weights=abs(T.ravel())**2,minlength=D)
                if route and mode == 'base':
                    assert np.max(abs(q-s**2)) < 2e-12
                err = [np.max(abs(p-abs(ideal)**2)),
                       np.max(abs(q-target)), np.max(abs(psi-phase*ideal))]
                assert max(err) < 5e-12
                maxima = np.maximum(maxima,err)
                ntest += 1
                if g.m == 4 and kind == 'positive':
                    gates = gatecounts(code)
                    print(mode,'routed' if route else 'plain',gates,'total',sum(gates['counts'].values()))
    print(ntest, 'gate replays. Max error in joint probability, folded probability and amplitude', maxima)


if __name__ == '__main__':
    check()
