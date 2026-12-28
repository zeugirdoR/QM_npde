"""Independent checks of the serialized gates, joint amplitudes and XOR convolution."""
from math import pi
import numpy as np
from scipy.linalg import hadamard
from echo_gate import qasm
from device import simulate


def twirl(p, shifts, theta, mode):
    out = np.asarray(p, float).copy()
    for h, a in zip(shifts, theta):
        w = (1-np.cos(a))/(4 if mode == 'dephased' else 2)
        out = (1-w)*out + w*out[np.arange(len(p)) ^ h]
    return out


def full(p, shifts, theta, mode):
    """Explicitly construct memory and copied-environment amplitudes for each k."""
    D = len(p)
    n = len(shifts)
    W = hadamard(D)/np.sqrt(D)
    c = W @ np.sqrt(p)
    width = n * (2 if mode == 'dephased' else 1)
    joint = np.zeros((1 << width, D))
    for k in range(D):
        col = np.array([c[k]])
        for i, (h, t) in enumerate(zip(shifts, theta)):
            a = t if (int(h) & k).bit_count()%2 else 0.
            if mode != 'dephased':
                col = np.kron([np.cos(a), np.sin(a)], col)
            else:
                # Memory then environment in little-endian order at each site.
                ca, sa = np.cos(a/2), np.sin(a/2)
                col = np.kron([ca*ca, ca*sa, -sa*sa, ca*sa], col)
        if mode == 'dephased' and n:
            # Group environment bits above memory bits in the encoded integer.
            col = col.reshape((2,)*(2*n)).transpose(
                list(range(0, 2*n, 2)) + list(range(1, 2*n, 2))).ravel()
        joint[:, k] = col
    return (joint @ W).ravel()


def main():
    rng = np.random.default_rng(1359035)
    maxerr = np.zeros(5)
    programs = 0
    for m in range(1, 6):
        D = 1 << m
        masks = [1, D-1, 1 ^ (D-1)]
        for trial in range(9):
            p = rng.dirichlet(np.full(D, .55))
            if trial == 0:
                shifts = []
            elif trial == 1:
                shifts = [0, 1, 1]
                p = np.eye(D)[D-1]
            elif trial == 2:
                shifts = masks
                p = np.full(D, 1/D)
            elif trial == 3:
                shifts = masks + [D-1]
                p[::2] = 0
                p /= p.sum()
            else:
                shifts = rng.integers(1, D, size=1 + trial%4)
            n = len(shifts)
            theta = rng.uniform(-2.3, 3.1, size=n)
            if trial in (0, 1, 3, 8):
                theta.fill(pi/2)
            elif trial == 4:
                theta.fill(0.)
            elif trial == 5:
                theta[::2] = pi/2
            arg = None if trial in (0, 1, 3, 8) else theta
            probs = {}
            for mode in ('coherent', 'dephased', 'one'):
                text = qasm(p, shifts, arg, mode)
                assert text.count('measure ') == m
                assert text.splitlines()[2] == f'qreg q[{m+n*(1+(mode=="dephased"))}];'
                out, amps = simulate(text)
                target = full(p, shifts, theta, mode)
                v = np.zeros_like(target, complex)
                for k, value in amps.items():
                    v[k] = value
                law = twirl(p, shifts, theta, mode)
                marginal = np.sum(abs(v.reshape(-1,D))**2, axis=0)
                errors = [max(abs(v-target)), max(abs(out-law)), max(abs(out-marginal)),
                          abs(1-out.sum()), 0.]
                maxerr = np.maximum(maxerr, errors)
                probs[mode] = out
                programs += 1
            maxerr[-1] = max(maxerr[-1], max(abs(probs['coherent']-probs['one'])))
    names = ['joint amplitude', 'address law versus XOR convolution', 'all-branch marginal',
             'normalization', 'two-pulse versus one-pulse law']
    print('Serialized OpenQASM programs tested', programs)
    print('45 inputs each in coherent, dephased and single-pulse modes')
    print('Widths m=1..5, up to four masks, with dependent, duplicate, empty and zero masks')
    for name, e in zip(names, maxerr):
        print('Maximum absolute error in', name, '%.6g' % e)
    assert np.max(maxerr) < 1.e-11


if __name__ == '__main__':
    main()
