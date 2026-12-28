"""Single-register phase rotations on overlapping address cuts.

The chronological pulse list contains (mask, angle) pairs. Set bits of the
mask specify the rotated block with bit zero least significant. Every Gram
matrix is fitted to the same initial root. The circuit is fixed before any
measurements. Only NumPy and SciPy are needed for synthesis and simulation.
"""
from collections import Counter
from operator import index
import re
import numpy as np
from scipy.linalg import cossin


def _inverse(gates):
    return [(g[0], -g[1], g[2]) if g[0] in ('ry', 'rz') else g
            for g in reversed(gates)]


def _mux(axis, bit, controls, angles):
    """Multiplexed Ry or Rz with the controls supplied least-significant first."""
    y = np.asarray(angles, float).copy()
    n = 1 << len(controls)
    assert y.shape == (n,)
    step = 1
    while step < n:
        block = y.reshape(-1, 2*step)
        a, b = block[:, :step].copy(), block[:, step:].copy()
        block[:, :step], block[:, step:] = a+b, a-b
        step *= 2
    y /= n
    gates = []
    for i in range(n):
        gray = i ^ (i >> 1)
        gates.append((axis, float(y[gray]), bit))
        if n > 1:
            nxt = (i+1) % n
            pos = (gray ^ nxt ^ (nxt >> 1)).bit_length()-1
            gates.append(('cx', controls[pos], bit))
    return gates


def _orthogonal(blocks):
    """Decompose blockdiag(blocks) as a left row-sign matrix times Ry layers.

    Every block is real orthogonal. Pushing signs left through each two-level
    rotation changes its angle by the product of the two signs. The final row
    signs commute with the eigenphases and cancel in the conjugation.
    """
    size = len(blocks[0])
    target = size.bit_length()-2
    if size == 2:
        a = np.stack(blocks)
        angles = 2*np.arctan2(-a[:, 0, 1], a[:, 0, 0])
        signs = np.ones((len(blocks), 2))
        signs[:, 1] = np.sign(np.linalg.det(a))
        return signs.ravel(), [(0, angles)]
    left, right, central = [], [], []
    for block in blocks:
        h = size//2
        u, theta, vt = cossin(block, p=h, q=h, separate=True)
        left.extend(u)
        right.extend(vt)
        central.append(2*theta)
    dl, gl = _orthogonal(left)
    dr, gr = _orthogonal(right)
    for bit, angles in [(target, np.concatenate(central))] + gl:
        pairs = dr.reshape(-1, 2, 1 << bit)
        gr.append((bit, angles*(pairs[:, 0]*pairs[:, 1]).ravel()))
    return dl*dr, gr


def _prepare(u):
    """Signed real, unit-norm vector on consecutive wires, including signs."""
    k = len(u).bit_length()-1
    gates = []
    for bit in reversed(range(k)):
        if bit:
            values = np.linalg.norm(u.reshape(-1, 2, 1 << bit), axis=2)
        else:
            values = u.reshape(-1, 2)
        angles = 2*np.arctan2(values[:, 1], values[:, 0])
        gates.extend(_mux('ry', bit, list(range(bit+1, k)), angles))
    return gates


def _diagonal(phases):
    """Diagonal phases on consecutive wires, with a common phase removed."""
    k = len(phases).bit_length()-1
    gates = []
    for bit in range(k):
        pairs = phases.reshape(-1, 2)
        gates.extend(_mux('rz', bit, list(range(bit+1, k)),
                          pairs[:, 1]-pairs[:, 0]))
        phases = pairs.mean(axis=1)
    return gates


def _phase(X, t):
    """Apply exp(-it XX^T) on the row wires, up to a global phase."""
    r, s = X.shape
    k = r.bit_length()-1
    if k > 1 and 3*s*(r-2) < r*r-2:
        # Per-column rephasing, avoiding a full r-by-r null-space basis.
        U, sigma, _ = np.linalg.svd(X, full_matrices=False)
        gates = []
        phases = np.zeros(r)
        for u, strength in zip(U.T, sigma):
            prep = _prepare(u)
            phases[0] = -t*strength**2
            gates.extend(_inverse(prep))
            gates.extend(_diagonal(phases))
            gates.extend(prep)
        return gates
    lam, U = np.linalg.eigh(X@X.T)
    _, layers = _orthogonal([U.T])
    basis = []
    for bit, angles in layers:
        controls = [j for j in range(k) if j != bit]
        basis.extend(_mux('ry', bit, controls, angles))
    return basis + _diagonal(-t*lam) + _inverse(basis)


def ops(p, seq):
    """Gate tuples before readout. Angles in radians, masks little endian."""
    p = np.asarray(p)
    if (p.ndim != 1 or len(p) < 4 or len(p) & (len(p)-1)
            or not np.isrealobj(p) or not np.all(np.isfinite(p))
            or p.min() < 0 or abs(p.sum()-1) > 1.e-9):
        raise ValueError('Require normalized real nonnegative 2^m masses')
    x = np.sqrt(p.astype(float))
    m = len(x).bit_length()-1
    gates = _prepare(x)
    cache = {}
    for mask, t in seq:
        mask, t = index(mask), float(t)
        if not 0 < mask < len(p)-1 or not np.isfinite(t):
            raise ValueError('Use a nonempty proper address mask and a finite angle')
        key = (mask, t)
        if key not in cache:
            wires = [j for j in range(m) if (mask >> j) & 1]
            rest = [j for j in range(m) if j not in wires]
            axes = [m-1-j for j in wires[::-1]+rest[::-1]]
            X = x.reshape((2,)*m).transpose(axes).reshape(1 << len(wires), -1)
            cache[key] = [(name, a if name != 'cx' else wires[a], wires[b])
                          for name, a, b in _phase(X, t)]
        gates.extend(cache[key])
    return gates


def compile_qasm(p, seq):
    gates = ops(p, seq)
    m = len(p).bit_length()-1
    lines = ['OPENQASM 2.0;', 'include "qelib1.inc";',
             f'qreg q[{m}];', f'creg c[{m}];']
    for name, *args in gates:
        if name in ('ry', 'rz'):
            name += f'({args.pop(0):.17e})'
        lines.append(name + ' ' + ','.join(f'q[{j}]' for j in args) + ';')
    lines.extend(f'measure q[{j}] -> c[{j}];' for j in range(m))
    return '\n'.join(lines)+'\n'


def inventory(qasm):
    """Return pre-readout counts, width and CNOT cost."""
    lines = qasm.splitlines()
    width = int(re.fullmatch(r'qreg q\[(\d+)\];', lines[2]).group(1))
    m = int(re.fullmatch(r'creg c\[(\d+)\];', lines[3]).group(1))
    counts = Counter(line.split()[0].split('(')[0] for line in lines[4:-m])
    return dict(counts, width=width, cx_equiv=counts['cx'])


def qasm_law(text):
    """Independently execute the serialized small-circuit gates on amplitudes."""
    lines = text.splitlines()
    if lines[:2] != ['OPENQASM 2.0;', 'include "qelib1.inc";']:
        raise ValueError('Unsupported header')
    width = int(re.fullmatch(r'qreg q\[(\d+)\];', lines[2]).group(1))
    m = int(re.fullmatch(r'creg c\[(\d+)\];', lines[3]).group(1))
    if width != m or width > 16:
        raise ValueError('Expected m phase qubits with m at most 16')
    if lines[-m:] != [f'measure q[{j}] -> c[{j}];' for j in range(m)]:
        raise ValueError('Unexpected output register')
    a = np.zeros(1 << width, complex)
    a[0] = 1.
    rows = np.arange(len(a))
    for line in lines[4:-m]:
        gate, wires = line[:-1].split()
        bits = [int(re.fullmatch(r'q\[(\d+)\]', w).group(1))
                for w in wires.split(',')]
        if max(bits) >= width or len(set(bits)) != len(bits):
            raise ValueError('Invalid wire')
        mask = 1 << bits[-1]
        if gate == 'cx' and len(bits) == 2:
            ctrl = sum(1 << j for j in bits[:-1])
            hit = rows[(rows & ctrl) == ctrl]
            a[hit] = a[hit ^ mask]
            continue
        parsed = re.fullmatch(r'(ry|rz)\(([^)]+)\)', gate)
        if parsed is None or len(bits) != 1:
            raise ValueError('Unknown gate')
        theta = float(parsed.group(2))
        zero = rows[(rows & mask) == 0]
        one = zero | mask
        if parsed.group(1) == 'rz':
            a[zero] *= np.exp(-.5j*theta)
            a[one] *= np.exp(.5j*theta)
        else:
            c, s = np.cos(theta/2), np.sin(theta/2)
            x, y = a[zero], a[one]
            a[zero], a[one] = c*x-s*y, s*x+c*y
    q = (abs(a)**2).reshape(-1, 1 << m).sum(axis=0)
    if abs(q.sum()-1) > 1.e-10:
        raise ArithmeticError('Circuit failed normalization')
    return q
