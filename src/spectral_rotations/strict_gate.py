"""OpenQASM 2 implementation of two phase-twisted exchanges and their records.

A and C occupy the low k bits of the respective address registers. The strict
version uses a data-dependent classical eigendecomposition before execution.
No gate depends on any measurement. Only copy AB is read out.
"""
from collections import Counter
from operator import index
import re
import numpy as np
from scipy.linalg import cossin
from swap_gate import _prepare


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


def _phase(p, k, t):
    """Synthesize exp(-it XX^T) on the k low bits, up to a global phase."""
    r = 1 << k
    X = np.sqrt(p.reshape(-1, r).T)
    lam, U = np.linalg.eigh(X@X.T)
    _, layers = _orthogonal([U.T])
    basis = []
    for bit, angles in layers:
        controls = [j for j in range(k) if j != bit]
        basis.extend(_mux('ry', bit, controls, angles))
    diagonal = []
    phases = -t*lam
    for bit in range(k):
        pairs = phases.reshape(-1, 2)
        diagonal.extend(_mux('rz', bit, list(range(bit+1, k)),
                             pairs[:, 1]-pairs[:, 0]))
        phases = pairs.mean(axis=1)
    return basis + diagonal + _inverse(basis)


def ops(p, k, t, mode='coherent', w=0.5):
    """Chronological gate tuples for S, D†, S, D. Angles in radians.

    Record mode uses a fresh qubit for each exchange. A flip is enabled with
    probability w. At w=1/2 the channel is pinching in the two eigenspaces
    of the corresponding involution, independent of the incoming state.
    """
    p = np.asarray(p)
    if (p.ndim != 1 or len(p) < 4 or len(p) & (len(p)-1)
            or not np.isrealobj(p) or not np.all(np.isfinite(p))
            or p.min() < 0 or abs(p.sum()-1) > 1.e-9):
        raise ValueError('Require normalized real nonnegative 2^m masses')
    p = p.astype(float)
    m = len(p).bit_length()-1
    k, t, w = index(k), float(t), float(w)
    if not 0 < k < m or not np.isfinite(t) or not 0 <= w <= 1:
        raise ValueError('Require 0 < k < m, finite t and 0 <= w <= 1')
    if mode not in ('coherent', 'record', 'single'):
        raise ValueError('Use coherent, record or single')
    prep = _prepare(p)
    gates = list(prep)
    if mode=='single':return gates+_phase(p,k,t)
    for name, a, b in prep:
        gates.append((name, a if name == 'ry' else m+a, m+b))
    D = _phase(p, k, t)
    for step in range(2):
        if step:
            gates.extend(_inverse(D))
        flag = 2*m+step
        if mode == 'record':
            gates.append(('ry', float(2*np.arcsin(np.sqrt(w))), flag))
        for a in range(k):
            b = a+m
            gates.extend([('cx', b, a),
                          ('ccx', flag, a, b) if mode == 'record' else ('cx', a, b),
                          ('cx', b, a)])
    gates.extend(D)
    return gates


def compile_qasm(p, k, t, mode='coherent', w=0.5):
    gates = ops(p, k, t, mode, w)
    m = len(p).bit_length()-1
    width = m if mode=='single' else 2*m+2*int(mode == 'record')
    lines = ['OPENQASM 2.0;', 'include "qelib1.inc";',
             f'qreg q[{width}];', f'creg c[{m}];']
    for name, *args in gates:
        if name in ('ry', 'rz'):
            name += f'({args.pop(0):.17e})'
        lines.append(name + ' ' + ','.join(f'q[{j}]' for j in args) + ';')
    lines.extend(f'measure q[{j}] -> c[{j}];' for j in range(m))
    return '\n'.join(lines)+'\n'


def inventory(qasm):
    """Return pre-readout counts, width and a six-CX/Toffoli estimate."""
    lines = qasm.splitlines()
    width = int(re.fullmatch(r'qreg q\[(\d+)\];', lines[2]).group(1))
    m = int(re.fullmatch(r'creg c\[(\d+)\];', lines[3]).group(1))
    counts = Counter(line.split()[0].split('(')[0] for line in lines[4:-m])
    return dict(counts, width=width, cx_equiv=counts['cx']+6*counts['ccx'])


def qasm_law(text):
    """Independently parse small emitted circuits and sum over all unused bits."""
    lines = text.splitlines()
    if lines[:2] != ['OPENQASM 2.0;', 'include "qelib1.inc";']:
        raise ValueError('Unsupported header')
    width = int(re.fullmatch(r'qreg q\[(\d+)\];', lines[2]).group(1))
    m = int(re.fullmatch(r'creg c\[(\d+)\];', lines[3]).group(1))
    if width not in (m, 2*m, 2*m+2) or width > 18:
        raise ValueError('Expected m, 2m or 2m+2 qubits, at most 18')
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
        if gate in ('cx', 'ccx') and len(bits) == len(gate):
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
