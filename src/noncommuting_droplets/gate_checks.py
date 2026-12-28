"""Verify serialized programs independently with analytic projector matrices.

Rebuild positive Fourier phases from integer grid coordinates, then propagate
dense joint marker-environment amplitudes. This avoids the compiler's own
basis changes, rotation decomposition and convolution routines.
"""
from math import pi
import numpy as np
from roots import Grid
import device
import pulse_gate


def projectors(g, wp, fq):
    D = g.M
    ix = np.arange(D)
    bits = (ix[:, None] >> np.arange(g.m)) & 1
    W = (1. - 2.*((bits @ bits.T) % 2))/np.sqrt(D)
    cells = (ix[:, None] >> (g.bits*np.arange(g.d))) & (g.B-1)
    F = np.exp((2j*pi/g.B)*(cells @ cells.T))/np.sqrt(D)
    return {'P': W[wp].T @ W[wp], 'Q': F[fq].conj().T @ F[fq]}


def dense(g, p, wp, fq, specs, tilt=0., dephase=()):
    A = projectors(g, wp, fq)
    Y = np.array([[0., -1j], [1j, 0.]])
    Z = np.diag([1., -1.])
    axes = {'P': Y, 'Q': np.cos(tilt)*Y+np.sin(tilt)*Z}
    z = np.zeros((1, 2*g.M), complex)
    z[0, :g.M] = np.sqrt(p)
    for i, (name, a) in enumerate(specs, 1):
        delta = (np.cos(a)-1.)*np.eye(2)-1j*np.sin(a)*axes[name]
        U = np.eye(2*g.M) + np.kron(delta, A[name])
        z = z @ U.T
        if i in dephase:
            q = np.zeros((2*len(z), 2*g.M), complex)
            q[:len(z), :g.M] = z[:, :g.M]
            q[len(z):, g.M:] = z[:, g.M:]
            z = q
    return z.ravel()


def main():
    rng = np.random.default_rng(58123901)
    errors = np.zeros(4)
    count = symmetric = active = tilted = decohered = 0
    max_width = 0
    for d, b in [(1, 1), (1, 2), (1, 3), (1, 4), (2, 2), (2, 3), (3, 1), (3, 2)]:
        g = Grid(d, b)
        D = g.M
        ix = np.arange(D)
        conjugate = sum(((-((ix >> (j*b)) & (g.B-1))) % g.B) << (j*b) for j in range(d))
        for j in range(8):
            p = rng.dirichlet(np.full(D, .65))
            wp = rng.random(D) < .5
            fq = rng.random(D) < .5
            if j < 7:
                fq = fq[np.minimum(ix, conjugate)]
            if j == 0:
                p = np.full(D, 1./D)
            elif j == 1:
                p = np.zeros(D)
                p[D-1] = 1.
            elif j == 2:
                wp[:] = False
            elif j == 3:
                fq[:] = True
            names = ['', 'QP', 'QPQP', 'PQQP', 'PQP', 'QPQP', 'PQQPPQ', 'PQQP'][j]
            specs = list(zip(names, rng.uniform(-pi, pi, len(names))))
            tilt = [0., .31, -.82, 0., 0., pi/2, .76, -.29][j]
            points = [()] if not specs else [(), (len(specs)//2,), tuple(range(1, len(specs)))]
            if j == 4:
                points += [(1, len(specs))]
            A = projectors(g, wp, fq)
            nc = np.linalg.norm(A['P'] @ A['Q'] - A['Q'] @ A['P']) > 1.e-9
            for dephase in points:
                text = pulse_gate.qasm(g, p, wp, fq, specs, tilt, dephase)
                ref = dense(g, p, wp, fq, specs, tilt, dephase)
                targets = (abs(ref.reshape(-1, D))**2).sum(axis=0)
                law, amps = device.simulate(text)
                got = np.zeros_like(ref)
                for k, v in amps.items():
                    got[k] = v
                n = g.m+1+len(dephase)
                assert text.splitlines()[2] == f'qreg q[{n}];'
                assert text.count('measure ') == g.m
                max_width = max(n, max_width)
                errors = np.maximum(errors, [max(abs(got-ref)), max(abs(law-targets)),
                                              abs(law.sum()-1.), abs(np.vdot(got,got)-1.)])
                count += 1
                active += int(nc and 'P' in names and 'Q' in names)
                symmetric += int(np.array_equal(fq, fq[conjugate]))
                tilted += int(tilt != 0. and 'Q' in names)
                decohered += int(bool(dephase))
    assert errors.max() < 1.e-11 and active > 0
    print('Serialized circuits', count, 'maximum qubits', max_width)
    print('Conjugate-symmetric Q masks', symmetric, 'noncommuting address projectors', active)
    print('Tilted pulses in', tilted, 'programs. Marker dephasing in', decohered, 'programs.')
    for label, value in zip(['joint amplitude', 'address probability', 'probability mass', 'joint squared norm'], errors):
        print('Maximum absolute error in', label, f'{value:.6g}')


if __name__ == '__main__':
    main()
