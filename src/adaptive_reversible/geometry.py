"""Post-disclosure circuit and geometry audit. Offline, no account or device calls."""
import json
import math
import sys
from pathlib import Path

import numpy as np
from qiskit.quantum_info import Statevector
from scipy.linalg import expm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'K48'))
import adaptive_magnifier as am  # noqa: E402

E = np.eye(8)[:, 0]
P = np.eye(8) - np.outer(E, E)
S = 2 * P - np.eye(8)
H = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2)
B = np.kron(np.kron(H, H), H)


def read(name):
    return json.loads((HERE / name).read_text())


def product(m):
    return np.kron(np.kron(m[2], m[1]), m[0])


def operator(source):
    """Independent construction via matrix exponentials, bit 0 on the right."""
    generator = np.array([[0., -1.], [1., 0.]])
    u = product([expm(a * generator / 2) for a in source['alpha']])
    if source['edge'] == 'none':
        return u
    i, j = am.parse_edge_name(source['edge'])
    factors = [np.eye(2)] * 3
    factors[i], factors[j] = generator, np.diag([1., -1.])
    return expm(source['theta'] * product(factors)) @ u


def audit(label, sources, fits):
    discrepancies, minima, biases, mismatches = [], [], [], []
    for source, fit in zip(sources, fits, strict=True):
        u, v = operator(source), operator(fit)
        w = v.T @ u
        phi = np.arccos(np.clip(w[0, 0], -1, 1))
        d = P @ (w - w.T) @ E / 2
        delta = w - np.eye(8)
        mismatches.append(np.linalg.norm(delta, 2))
        np.testing.assert_allclose(d - P @ w @ E, P @ delta.T @ delta @ E / 2,
                                   rtol=0, atol=1e-13)
        reconstructed = v @ (np.sqrt(1 - d @ d) * E + d)
        biases.append(np.linalg.norm(abs(reconstructed) - abs(u @ E)) / np.sqrt(2))
        gates = [am.build_qiskit_source_circuit(
            am.parse_edge_name(s['edge']), s['alpha'], s['theta'], uniform_template=pad)
            for s, pad in ((source, True), (fit, False))]
        for swap, m in enumerate((w, w.T)):
            direct = m @ S @ m.T @ S @ m @ E
            # sin(3 phi)/sin(phi) = 4 cos(phi)^2 - 1, continuous at zero.
            reference = np.cos(3 * phi) * E + (4 * w[0, 0]**2 - 1) * (P @ m @ E)
            np.testing.assert_allclose(direct, reference, rtol=0, atol=1e-13)
            minima.append(min(B @ direct))
            for flat in (False, True):
                circuit = am.build_qiskit_magnifier_circuit(
                    *gates, m=3, flat=flat, swapped=bool(swap), measure=False)
                actual = Statevector.from_instruction(circuit).data
                expected = B @ reference if flat else reference
                discrepancies.append(max(abs(actual - expected)))
    if max(discrepancies) >= 1e-11 or min(minima) <= 0:
        raise ValueError('Circuit or ideal sign check failed')
    print(f'{label}: {len(discrepancies)} circuits, maximum error {max(discrepancies):.3g}')
    print(f'  min flat amplitude {min(minima):.8f}, max operator mismatch {max(mismatches):.8f}')
    print(f'  noiseless balanced raw H, mean {np.mean(biases):.9f}, max {max(biases):.9f}')


def expected_h(rank, n):
    return math.gamma((rank + 1)/2) / (2 * math.sqrt(n) * math.gamma(rank/2))


def order_errors():
    """Compare the two sign-aligned errors with the same forward residual."""
    entries = []
    for source, fit, estimate in zip(read('K48/sealed.json')['sources'],
                                     read('K48/run.json')['fits'],
                                     read('K48/quantum.json')['estimates'], strict=True):
        w = operator(fit).T @ operator(source)
        target = w[1:, 0]
        a = np.asarray(estimate['d_ordinary']) - target
        # The archived field already contains the negative swapped estimate.
        b = np.asarray(estimate['d_swapped']) - target
        mean = np.asarray(estimate['d_balanced']) - target
        np.testing.assert_allclose(mean, (a + b)/2, rtol=0, atol=1e-15)
        entries.append([a @ a, b @ b, a @ b, mean @ mean])
    aa, bb, ab, mm = np.mean(entries, axis=0)
    np.testing.assert_allclose(mm, (aa + bb + 2*ab)/4, rtol=1e-12)
    print(f'Order errors, mean squared tangent error {aa:.9g}, {bb:.9g}, balanced {mm:.9g}')
    print(f'  mean cross product {ab:.9g}, zero-cross reference {(aa + bb)/4:.9g}')
    print(f'  negative inner products {sum(r[2] < 0 for r in entries)} / {len(entries)}')


if __name__ == '__main__':
    pilot = read('pilot/ledger.json')
    audit('Development', pilot['sources'], pilot['stage1']['fits'])
    audit('K48', read('K48/sealed.json')['sources'], read('K48/run.json')['fits'])
    order_errors()
    scores = read('K48/scores.json')
    contrast = scores['diagnostics']['contrast']
    print(f'Local model, F = {contrast:.8f}, break-even F = {math.sqrt(30000/72000):.8f}')
    for n in (30000, 72000 * contrast**2):
        projected = np.mean([expected_h(r, n) for r in (3, 4, 4)])
        print(f'  N = {n:.3f}, raw H {expected_h(7, n):.9f}, graph H {projected:.9f}')
    for before, after in [('individual', 'pooled'), ('raw', 'quantum'), ('bayes', 'quantum')]:
        delta = np.array([r[before] - r[after] for r in scores['rows']])
        print(f'{after} vs {before}: {sum(delta > 0)} improved, mean gain {delta.mean():.9f}, '
              f'five largest gains / net gain {np.sort(delta)[-5:].sum()/delta.sum():.5f}')
