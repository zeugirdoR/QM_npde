"""Entangled streaming readout, with independent physical and Dicke simulations.

The classical stream z controls the common Y angle on each memory qubit.
QASM q[0] is the least significant bit in a full state-vector index. Dicke
index r counts ones. The full simulator returns the state immediately before
the terminal measurement of all qubits. Nothing is measured during training.
"""
from math import comb, isfinite, sqrt
from operator import index
import re
import numpy as np


def _settings(z, w, K, a, kappa):
    K = index(K)
    if K < 2 or not isfinite(w) or w < 1:
        raise ValueError('Require K >= 2 and finite w >= 1')
    if not isfinite(a) or not isfinite(kappa):
        raise ValueError('Pulse scales must be finite')
    if any(b not in (0, 1) for b in z):
        raise ValueError('All observations must be binary')
    return K, float(len(z) + w)


def export(z, w, K, a=1., kappa=1.):
    """OpenQASM 2 for the unrolled sequence. Every observed bit gets a layer."""
    K, L = _settings(z, w, K, a, kappa)
    program = ['OPENQASM 2.0;', 'include "qelib1.inc";',
               f'qreg q[{K}];', f'creg c[{K}];']
    program.extend(f'h q[{j}];' for j in range(K))
    zz = 2.*kappa/((K-1)*L)
    for bit in z:
        theta = -(2*int(bit)-1)*a/L
        for j in range(K):
            program.append(f'ry({theta:.17e}) q[{j}];')
        for i in range(K):
            for j in range(i+1, K):
                program.append(f'cx q[{i}],q[{j}];')
                program.append(f'rz({zz:.17e}) q[{j}];')
                program.append(f'cx q[{i}],q[{j}];')
    program.extend(f'measure q[{j}] -> c[{j}];' for j in range(K))
    return '\n'.join(program) + '\n'


def symmetric(z, w, K, a=1., kappa=1.):
    """Evolve in the normalized Dicke basis by diagonalizing collective J_y."""
    K, L = _settings(z, w, K, a, kappa)
    psi = np.array([sqrt(comb(K, r)/(1 << K)) for r in range(K+1)], complex)
    if len(z) == 0:
        return psi
    r = np.arange(K+1, dtype=float)
    edge = 0.5j*np.sqrt((K-r[:-1])*(r[:-1]+1.))
    Jy = np.diag(edge, -1) + np.diag(np.conj(edge), 1)
    eigen, U = np.linalg.eigh(Jy)
    # Positive theta when the bit is zero. The other angle reverses its sign.
    zero = (U*np.exp(-1j*a*eigen/L)) @ U.conj().T
    pair_sum = ((K-2*r)**2 - K)/2
    phase = np.exp(-1j*kappa*pair_sum/((K-1)*L))
    steps = (phase[:, None]*zero, phase[:, None]*zero.conj().T)
    for b in z:
        psi = steps[int(b)] @ psi
    norm = np.linalg.norm(psi)
    if abs(norm - 1.) > 1.e-7:
        raise ArithmeticError('Unexpected loss of normalization')
    return psi / norm


# This interpreter uses only the text of the serialized elementary program.
# Neither the spin generator nor the pulse formulas appear in the gate loop.
def simulate(text):
    """Return a premeasurement full ket for the gate subset used by export."""
    code = [s.strip() for s in text.splitlines() if s.strip()]
    if code[:2] != ['OPENQASM 2.0;', 'include "qelib1.inc";']:
        raise ValueError('Unexpected header')
    K = int(re.fullmatch(r'qreg q\[(\d+)\];', code[2]).group(1))
    if K < 1 or K > 20 or code[3] != f'creg c[{K}];':
        raise ValueError('Invalid registers or excessive state-vector size')
    vec = np.zeros(1 << K, dtype=complex)
    vec[0] = 1.
    ids = np.arange(len(vec))
    swaps = {}
    read = set()
    for line in code[4:]:
        if line.startswith('measure '):
            j, c = map(int, re.fullmatch(r'measure q\[(\d+)\] -> c\[(\d+)\];', line).groups())
            if j >= K or j != c or j in read:
                raise ValueError('Invalid measurement wiring')
            read.add(j)
            continue
        if read:
            raise ValueError('Mid-circuit measurement')
        if line.startswith('cx '):
            i, j = map(int, re.fullmatch(r'cx q\[(\d+)\],q\[(\d+)\];', line).groups())
            if i == j or max(i, j) >= K:
                raise ValueError('Invalid controlled gate')
            if (i, j) not in swaps:
                lo = ids[((ids >> i) & 1).astype(bool) & ((ids & (1 << j)) == 0)]
                swaps[i, j] = (lo, lo+(1 << j))
            lo, hi = swaps[i, j]
            vec[lo], vec[hi] = vec[hi], vec[lo]
            continue
        gate, value, wire = re.fullmatch(r'(h|ry|rz)(?:\(([^)]+)\))? q\[(\d+)\];', line).groups()
        j = int(wire)
        if j >= K:
            raise ValueError('Wire index too large')
        # Order axes as upper bits, addressed bit, lower bits.
        pair = vec.reshape(-1, 2, 1 << j)
        if gate == 'rz':
            phase = np.exp(.5j*float(value))
            pair[:, 0] *= phase.conjugate()
            pair[:, 1] *= phase
        else:
            x, y = pair[:, 0].copy(), pair[:, 1].copy()
            if gate == 'h':
                pair[:, 0], pair[:, 1] = (x+y)/sqrt(2.), (x-y)/sqrt(2.)
            elif gate == 'ry':
                angle = float(value)/2
                c, s = np.cos(angle), np.sin(angle)
                pair[:, 0], pair[:, 1] = c*x-s*y, s*x+c*y
    if len(read) != K:
        raise ValueError('Each memory qubit must be read')
    if abs(np.linalg.norm(vec)-1.) > 1.e-8:
        raise ArithmeticError('Gate simulator lost normalization')
    return vec


def one_qubit_entropy(ket):
    """Bits of entanglement across q[0] versus the rest, for a pure full ket."""
    amplitudes = np.asarray(ket).reshape(-1, 2)
    e = np.linalg.eigvalsh(amplitudes.conj().T @ amplitudes)
    e = e[e > 1.e-15]
    return float(-e @ np.log2(e))


def check():
    rng = np.random.default_rng(49073)
    cases = 0
    top_error = top_law = top_entropy = 0.
    for K in (2, 3, 4, 5, 6, 7):
        r = np.array([x.bit_count() for x in range(1 << K)])
        mult = np.array([comb(K, j) for j in range(K+1)])
        for n in (0, 1, 5, 12, 25):
            segments = [rng.integers(0, 2, n, dtype=np.uint8)]
            if n == 5:
                segments += [[0]*n, [1]*n, [1, 0, 1, 0, 1]]
            for z in segments:
                for w, a, kappa in ((1., 1., 1.), (3., 1.2, 0.), (1.5, 0., 1.2), (2., -.85, -.45)):
                    code = export(z, w, K, a, kappa)
                    assert code.count('\ncx ') == n*K*(K-1)
                    assert code.count('\nrz(') == n*K*(K-1)//2
                    assert code.count('\nry(') == n*K
                    assert code.count('\nmeasure ') == K
                    vec = simulate(code)
                    spin = symmetric(z, w, K, a, kappa)
                    full = spin[r]/np.sqrt(mult[r])
                    top_error = max(top_error, float(np.max(abs(full-vec))))
                    law = np.bincount(r, weights=abs(vec)**2)
                    top_law = max(top_law, float(np.max(abs(abs(spin)**2-law))))
                    entropy = one_qubit_entropy(vec)
                    top_entropy = max(top_entropy, entropy)
                    if kappa == 0 or n == 0:
                        assert abs(entropy) < 1.e-10
                    cases += 1
    assert top_error < 1.e-11 and top_law < 1.e-11
    print('Serialized QASM vs normalized Dicke simulation', cases, 'cases, K=2 through 7')
    print('Maximum absolute errors in amplitudes and count probabilities', top_error, top_law)
    print('Largest one-qubit entropy, bits', top_entropy)
    K = 5
    z = [1]*4+[0]*4
    r = np.array([i.bit_count() for i in range(1 << K)])
    for kappa in (0., 1.):
        x = simulate(export(z, 1., K, kappa=kappa))
        y = simulate(export(z[::-1], 1., K, kappa=kappa))
        px = np.bincount(r, weights=abs(x)**2)
        py = np.bincount(r, weights=abs(y)**2)
        tv = .5*np.sum(abs(px-py))
        ent = one_qubit_entropy(x)
        means = [float(u @ np.arange(K+1)/K) for u in (px, py)]
        if kappa:
            assert tv > 1.e-5 and ent > 1.e-5 and abs(means[0]-means[1]) > 1.e-5
        else:
            assert tv < 1.e-11 and abs(ent) < 1.e-11
        print('K=5, 11110000 vs 00001111, w=1, twist', kappa,
              'TV', float(tv), 'entropy in bits', ent, 'mean ones fractions', means)
    print('PASS')


if __name__ == '__main__':
    check()
