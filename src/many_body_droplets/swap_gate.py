"""Three identical density registers, one swap flag and a two-bit memory.

Only NumPy and the standard library are required. The simulator parses the
serialized gates. It never calls the contraction formulas or the compiler.
"""
from collections import Counter
from operator import index
import re
import numpy as np


def _prepare(p):
    """Little-endian loading of nonnegative amplitudes via Gray-code Ry."""
    m = len(p).bit_length()-1
    gates = []
    for j in reversed(range(m)):
        v = p.reshape(-1, 2, 1 << j).sum(axis=2)
        y = 2*np.arctan2(np.sqrt(v[:, 1]), np.sqrt(v[:, 0]))
        n = len(y)
        stride = 1
        while stride < n:
            h = y.reshape(-1, 2*stride)
            a, b = h[:, :stride].copy(), h[:, stride:].copy()
            h[:, :stride], h[:, stride:] = a+b, a-b
            stride *= 2
        y /= n
        for i in range(n):
            gray = i ^ (i >> 1)
            gates.append(('ry', float(y[gray]), j))
            if n > 1:
                nxt = (i+1) % n
                bit = (gray ^ nxt ^ (nxt >> 1)).bit_length()-1
                gates.append(('cx', j+1+bit, j))
    return gates


def ops(p, k, t, sign=1, record='none', compact=True):
    """Return gates before readout. k is the number of low bits in A."""
    p = np.asarray(p)
    if (p.ndim != 1 or len(p) < 4 or len(p) & (len(p)-1)
            or not np.isrealobj(p) or not np.all(np.isfinite(p))
            or p.min() < 0 or abs(p.sum()-1) > 1e-9):
        raise ValueError('Expected normalized nonnegative vector of size 2^m, m >= 2')
    m = len(p).bit_length()-1
    k = index(k)
    t = float(t)
    if not 0 < k < m or sign not in (1, -1) or not np.isfinite(t):
        raise ValueError('Need 0 < k < m, sign +1 or -1 and a finite t')
    if record not in ('none', 'block', 'all'):
        raise ValueError('Use none, block or all records')
    i, j, flag, env = 3*m, 3*m+1, 3*m+2, 3*m+3
    prep = _prepare(p.astype(float))
    gates = []
    for offset in (0, m, 2*m):
        for gate in prep:
            if gate[0] == 'ry':
                gates.append(('ry', gate[1], offset+gate[2]))
            else:
                gates.append(('cx', offset+gate[1], offset+gate[2]))

    def tag(start, count):
        # H controlled-swap H coherently labels the negative swap eigenspace.
        g = [('h', flag)]
        for a in range(start, start+count):
            b = a+m
            g.extend([('cx', b, a), ('ccx', flag, a, b), ('cx', b, a)])
        return g + [('h', flag)]

    def inverse(seq):
        return [(axis, -a) for axis, a in reversed(seq)]

    P, Q = tag(0, m), tag(m, k)
    A = [('X', t), ('Z', t), ('X', -t), ('Z', -t)]
    B = [(axis, -a) for axis, a in A]
    if sign < 0:
        A = inverse(A)
    blocks = [(P, A), (Q, B), (P, inverse(A)), (Q, inverse(B))]
    # T fixes the input. The last S acts only on discarded wires.
    if compact: blocks = blocks[1:3]
    for b, (label, seq) in enumerate(blocks):
        gates += label
        for r, (axis, a) in enumerate(seq):
            # CX(j,i) Y_i CX(j,i) = Y_i Z_j. The flag controls Ry(2a).
            wrap = ([('h', j)] if axis == 'X' else []) + [('cx', j, i)]
            gates += wrap + [('ry', a, i), ('cx', flag, i),
                             ('ry', -a, i), ('cx', flag, i)] + wrap[::-1]
            if record == 'all' and 4*b+r < 4*len(blocks)-1:
                gates.append(('cx', i, env))
                env += 1
        gates += label[::-1]
        if record == 'block' and b < len(blocks)-1:
            gates += [('cx', i, env), ('cx', j, env+1)]
            env += 2
    return gates


def compile_qasm(p, k, t, sign=1, record='none', compact=True):
    """Emit OpenQASM 2.0. Read out only copy 1, with bit zero least significant."""
    gates = ops(p, k, t, sign, record, compact)
    m = len(p).bit_length()-1
    width = 3*m+3+({'none': 0, 'block': 2, 'all': 7} if compact else {'none': 0, 'block': 6, 'all': 15})[record]
    lines = ['OPENQASM 2.0;', 'include "qelib1.inc";',
             f'qreg q[{width}];', f'creg c[{m}];']
    for name, *args in gates:
        if name == 'ry':
            name += f'({args.pop(0):.17e})'
        lines.append(name + ' ' + ','.join(f'q[{a}]' for a in args) + ';')
    lines.extend(f'measure q[{i}] -> c[{i}];' for i in range(m))
    return '\n'.join(lines)+'\n'


def inventory(qasm):
    """Gate inventory excluding readout. Six CX per standard Toffoli."""
    lines = qasm.splitlines()
    width = int(re.fullmatch(r'qreg q\[(\d+)\];', lines[2]).group(1))
    m = int(re.fullmatch(r'creg c\[(\d+)\];', lines[3]).group(1))
    counts = Counter(x.split()[0].split('(')[0] for x in lines[4:-m])
    return dict(counts, width=width, cx_equiv=counts['cx']+6*counts['ccx'])


def qasm_law(qasm):
    """Simulate emitted gates for small grids and trace every unused register.

    The state is a real density factor V, rho=V V^T. A record qubit is
    never reused. Its exact channel concatenates the two projected factors.
    Orthogonalize large factors by SVD, removing only numerical null columns.
    """
    lines = qasm.splitlines()
    if lines[:2] != ['OPENQASM 2.0;', 'include "qelib1.inc";']:
        raise ValueError('Unsupported header')
    width = int(re.fullmatch(r'qreg q\[(\d+)\];', lines[2]).group(1))
    m = int(re.fullmatch(r'creg c\[(\d+)\];', lines[3]).group(1))
    if lines[-m:] != [f'measure q[{i}] -> c[{i}];' for i in range(m)]:
        raise ValueError('Unexpected readout')
    active = 3*m+3
    if m > 5 or width < active:
        raise ValueError('Independent gate simulation is for m <= 5')
    size = 1 << active
    V = np.zeros((size, 1))
    V[0, 0] = 1.
    rows = np.arange(size)
    next_record = active
    for line in lines[4:-m]:
        gate, wires = line[:-1].split()
        bits = [int(re.fullmatch(r'q\[(\d+)\]', w).group(1)) for w in wires.split(',')]
        if len(set(bits)) != len(bits) or max(bits) >= width:
            raise ValueError('Invalid wires')
        if max(bits) >= active:
            if gate != 'cx' or len(bits) != 2 or bits[1] != next_record or bits[0] >= active:
                raise ValueError('Expected a fresh unused record')
            next_record += 1
            zero = (rows & (1 << bits[0])) == 0
            D = np.zeros((size, 2*V.shape[1]))
            D[zero, :V.shape[1]] = V[zero]
            D[~zero, V.shape[1]:] = V[~zero]
            if D.shape[1] > 16:
                U, s, _ = np.linalg.svd(D, full_matrices=False)
                keep = s > 2e-14
                V = U[:, keep]*s[keep]
            else:
                V = D
            continue
        target = 1 << bits[-1]
        if gate in ('cx', 'ccx') and len(bits) == len(gate):
            mask = sum(1 << j for j in bits[:-1])
            select = rows[(rows & mask) == mask]
            V[select] = V[select ^ target]
            continue
        if len(bits) != 1:
            raise ValueError('Unexpected controls')
        if gate == 'h':
            a = b = c = 1/np.sqrt(2.)
            d = -a
        else:
            theta = float(re.fullmatch(r'ry\(([^)]+)\)', gate).group(1))
            a = d = np.cos(theta/2)
            c = np.sin(theta/2)
            b = -c
        zero = rows[(rows & target) == 0]
        one = zero | target
        u, v = V[zero], V[one]
        V[zero], V[one] = a*u+b*v, c*u+d*v
    law = np.einsum('ij,ij->i', V, V)
    if next_record != width or law[size//2:].sum() > 1e-11 or abs(law.sum()-1) > 1e-10:
        raise ArithmeticError('Record, clean flag or normalization failure')
    return law.reshape(-1, 1 << m).sum(0)
