"""Independent direct physical amplitudes vs. serialized OpenQASM evolution."""
import numpy as np
from scipy.linalg import hadamard
from cor_gate import qasm, decode
from device import simulate


def physical(c, l, p, specs):
    D = len(c)
    m = D.bit_length()-1
    def coords(k, r):
        rot = ((r << 1) & (D-1)) | (r >> (m-1))
        return k, k ^ r, k ^ rot
    state = np.zeros((D, D, D))
    for k in range(D):
        for r in range(1 << l):
            w = r.bit_count()
            state[coords(k, r)] = c[k] * np.sqrt(p**w * (1-p)**(l-w))
    for i, delta, angles in specs:
        for k, t in enumerate(angles):
            for r in range(1 << l):
                if not (r & (1 << i)):
                    a = coords(k, r)
                    b = coords(k ^ delta, r ^ (1 << i))
                    x, y = state[a], state[b]
                    co, si = np.cos(t), np.sin(t)
                    state[a] = co*x - si*y
                    state[b] = si*x + co*y
    W = hadamard(D)/np.sqrt(D)
    out = np.einsum('ai,bj,ck,ijk->abc', W, W, W, state, optimize=True)
    M = np.array([[state[coords(k, r)] for r in range(1 << l)] for k in range(D)])
    return out.ravel(order='F'), np.sum((W @ M)**2, axis=1)


def main():
    rng = np.random.default_rng(3190142)
    maxerr = np.zeros(4)
    count = 0
    for m in (2, 3, 4, 5):
        D = 1 << m
        for l in (1, (m+1)//2, m):
            for which, p in enumerate((.25, .643, 0., 1.)):
                c = rng.normal(size=D)
                if which == 2:
                    c[2:] = 0
                c /= np.linalg.norm(c)
                seq = []
                for i in range(l):
                    # Both endpoints differ on all three physical arms.
                    mask = rng.choice([h for h in range(1, D)
                                       if h not in (1 << i, 1 << ((i+1) % m))])
                    seq.append((i, int(mask), rng.uniform(-2., 2., size=D)))
                specs = [seq, seq+seq[::-1], [], seq[::-1]][which]
                target, q = physical(c, l, p, specs)
                for full in (False, True):
                    text = qasm(c, l, p, specs, full=full)
                    prob, amps = simulate(text)
                    v = np.zeros(len(prob), complex)
                    for k, a in amps.items():
                        v[k] = a
                    got = np.bincount(decode(np.arange(len(prob)), m), weights=prob, minlength=D)
                    maxerr = np.maximum(maxerr, [np.max(np.abs(v-target)),
                        np.max(np.abs(prob-target**2)), np.max(np.abs(q-got)),
                        abs(1.-prob.sum())])
                    count += 1
    print('OpenQASM programs tested', count, 'including explicit and cancelled encodings')
    for name, err in zip(('amplitude', 'three-register joint probability',
                          'decoded probability', 'normalization'), maxerr):
        print('maximum absolute error in', name, '%.5g' % err)
    assert np.max(maxerr) < 1.e-11


if __name__ == '__main__':
    main()
