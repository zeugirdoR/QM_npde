"""The magnifier as a circuit: q qubits, product fit, weak hidden links in the source."""
import numpy as np, sys, warnings; warnings.filterwarnings('ignore')
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
Q = 3
FIT = [0.9, 1.3, 1.1][:Q]                         # one rotation per qubit: the product fit
LINK = [0.12, -0.10]                              # hidden real two-qubit rotations
SHIFT = [0.03, -0.025, 0.035]                    # small errors in the fitted angles
def fit():
    c = QuantumCircuit(Q)
    for i, t in enumerate(FIT): c.ry(t, i)
    return c
def source(null=False, tpl=None):
    """null=True: the same circuit without the misfit. tpl: two parameters (z for the shifts, z for the links), so that both
    versions are compiled from one template and have the same gates."""
    c = QuantumCircuit(Q); z = tpl if tpl is not None else (0. if null else 1.)
    for i, t in enumerate(FIT): c.ry(t + z * SHIFT[i], i)
    for i, t in enumerate(LINK): c.cx(i, i + 1); c.ry(z * t, i); c.cx(i, i + 1)
    return c
def flip0(c):                                     # sign change of |0...0>
    c.x(range(Q))
    if Q == 3: c.h(2); c.ccx(0, 1, 2); c.h(2)
    else: c.cz(0, 1)
    c.x(range(Q))
def circuit(m, measure=True, null=False, flat=True, tpl=None):
    U, V = source(null, tpl), fit(); c = QuantumCircuit(Q); c.compose(U, inplace=True)
    for _ in range((m - 1) // 2):
        c.compose(V.inverse(), inplace=True); flip0(c); c.compose(V, inplace=True)
        c.compose(U.inverse(), inplace=True); flip0(c); c.compose(U, inplace=True)
    c.compose(V.inverse(), inplace=True)
    if flat: c.h(range(Q))
    if measure: c.measure_all()
    return c
W = np.array([[(-1) ** bin(i & j).count('1') for j in range(2 ** Q)] for i in range(2 ** Q)]) / 2 ** (Q / 2)
def target():
    v = np.real(Statevector(source().compose(fit().inverse())).data); return v * np.sign(v[0])
def read(p, m):
    """Misfit direction by direction from outcome frequencies: undo the Hadamards on sqrt(p), then divide the angle by m."""
    a = W @ np.sqrt(np.maximum(p, 0)); s = np.linalg.norm(a[1:]); ph = np.arctan2(s, a[0]); return a[1:] / s * np.sin(ph / m)
if __name__ == '__main__':
    d = target(); th = np.arccos(d[0]); print('misfit angle %.3f, 1 - overlap^2 = %.4f' % (th, np.sin(th) ** 2)); print('amplitudes', d.round(4))
    for m in (1, 3, 5):
        v = Statevector(circuit(m, False)).data; v = np.real(v); w = W @ v; w *= np.sign(w[0])
        pred = np.r_[np.cos(m * th), np.sin(m * th) * d[1:] / np.sin(th)]
        print('m', m, 'circuit against formula %.1e' % np.abs(w - pred).max(), 'exact readout error %.1e' % np.abs(read(v ** 2, m) - d[1:]).max(), 'smallest outcome amplitude %.3f' % (v * np.sign(v.sum())).min())
