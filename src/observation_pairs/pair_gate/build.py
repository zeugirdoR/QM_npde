"""Compile an interaction between two observed row labels into OpenQASM 2."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def exchange(j, m, theta):
    """Use the XOR of A and B to select the singly-occupied vertical subspace."""
    A, B = j, j + m
    return [f'cx q[{A}],q[{B}];',
            f'ry({theta:.17g}) q[{A}];',
            f'cx q[{B}],q[{A}];',
            f'ry({-theta:.17g}) q[{A}];',
            f'cx q[{B}],q[{A}];',
            f'cx q[{A}],q[{B}];']


def circuit(x, xp, m, bits=1, a=.55, u=1., L=1, masks=None, edges=True, boundary=None, phi=math.pi):
    """Prepare A=x, B=xp, apply L sweeps and read all of A, low bit first."""
    if any(type(k) is not int for k in [x, xp, m, bits, L]) or min(m, bits, L) < 1 or m % bits:
        raise ValueError('Use integer labels, positive depth and m a positive multiple of bits')
    if not all(math.isfinite(v) for v in [a, u, phi]):
        raise ValueError('Angles and the exponent must be finite')
    masks = [0]*L if masks is None else list(masks)
    boundary = [0]*(L-1) if boundary is None else list(boundary)
    if len(masks) != L or len(boundary) != L-1:
        raise ValueError('Use one mask per midpoint and one per internal boundary')
    if any(type(v) is not int or not 0 <= v < 1 << m for v in [x, xp, *masks, *boundary]):
        raise ValueError('Every label and mask must be an integer fitting m bits')
    out = ['OPENQASM 2.0;', 'include "qelib1.inc";', f'qreg q[{2*m}];', f'creg c[{m}];']
    out.extend(f'x q[{j}];' for j in range(2*m) if (x | (xp << m)) >> j & 1)

    def phases(mask):
        out.extend(f'z q[{j}];' for j in range(m) if mask >> j & 1)

    for ell in range(L):
        angles = [a * 2.**(-u*(j % bits)) * (1. + .35*math.sin(ell*(j+1))) for j in range(m)]
        if not all(math.isfinite(t) for t in angles):
            raise ValueError('Non-finite exchange angle')
        for j, t in enumerate(angles):
            out.extend(exchange(j, m, t))
        if edges:
            for j in range(m-1):
                if phi == math.pi:
                    out.append(f'cz q[{j}],q[{j+1}];')
                else:
                    # 2xy = x + y - (x XOR y).
                    out.extend([f'u1({phi/2:.17g}) q[{j}];',
                                f'u1({phi/2:.17g}) q[{j+1}];',
                                f'cx q[{j}],q[{j+1}];',
                                f'u1({-phi/2:.17g}) q[{j+1}];',
                                f'cx q[{j}],q[{j+1}];'])
        phases(masks[ell])
        for j in reversed(range(m)):
            out.extend(exchange(j, m, -angles[j]))
        if ell < L-1:
            phases(boundary[ell])
    out.extend(f'measure q[{j}] -> c[{j}];' for j in range(m))
    return '\n'.join(out)+'\n'


def row_label(row, bits):
    """Pack floor(2^bits * coordinate), low-index coordinates first."""
    if type(bits) is not int or bits < 1 or len(row) == 0 or not all(0 <= v < 1 for v in row):
        raise ValueError('Expected a nonempty unit-cube row and positive integer bit count')
    return sum(int(v*(1 << bits)) << (j*bits) for j, v in enumerate(row))


def examples():
    for same in [0, 15]:
        yield f'm4_{same:02}_{same:02}_s1', dict(m=4, x=same, xp=same)
    for mask in range(16):
        yield f'm4_00_15_mask{mask:02}', dict(m=4, x=0, xp=15, masks=[mask])
    for mask in range(16):
        yield f'm4_00_15_half_mask{mask:02}', dict(m=4, x=0, xp=15, masks=[mask], phi=math.pi/2)
    yield 'm4_00_15_half_s3', dict(m=4, x=0, xp=15, L=3, phi=math.pi/2)
    yield 'm6_12_41_half_s3', dict(m=6, bits=2, x=12, xp=41, L=3, phi=math.pi/2)
    for m, bits, pairs in [(3, 1, [(0, 7), (1, 6), (2, 2), (3, 5), (7, 0)]),
                           (4, 1, [(5, 10), (4, 13), (9, 9), (15, 0)]),
                           (6, 2, [(0, 63), (12, 41), (21, 21), (42, 21)])]:
        for x, xp in pairs:
            for L in (1, 3):
                yield f'm{m}_{x:02}_{xp:02}_s{L}', dict(m=m, x=x, xp=xp, bits=bits, L=L)
    for L in (1, 3):
        yield f'm4_00_15_no_edges_s{L}', dict(m=4, x=0, xp=15, L=L, edges=False)
    yield 'm4_00_15_s3', dict(m=4, x=0, xp=15, L=3)
    yield 'm4_00_15_s3_masks', dict(m=4, x=0, xp=15, L=3, masks=[11, 1, 7], boundary=[5, 2])
    yield 'm6_03_52_s3_custom', dict(m=6, x=3, xp=52, bits=3, a=.36, u=.35, L=3)
    yield 'm3_01_06_zero', dict(m=3, x=1, xp=6, a=0.)


def build():
    rows = []
    for stem, changes in examples():
        cfg = dict(bits=1, a=.55, u=1., L=1, edges=True, phi=math.pi)
        cfg.update(changes)
        cfg.setdefault('masks', [0]*cfg['L'])
        cfg.setdefault('boundary', [0]*(cfg['L']-1))
        code = circuit(**cfg).encode('ascii')
        file = stem+'.qasm'
        (HERE/file).write_bytes(code)
        rows.append(dict(file=file, sha256=hashlib.sha256(code).hexdigest(), **cfg))
    if len(set(r['file'] for r in rows)) != len(rows):
        raise RuntimeError('Fixture name collision')
    (HERE/'manifest.json').write_text(json.dumps(rows, indent=2)+'\n')
    print('Compiled', len(rows), 'programs.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save', action='store_true', help='Rebuild the example programs and manifest')
    parser.add_argument('--x', type=int, default=0)
    parser.add_argument('--xp', type=int, default=15)
    parser.add_argument('--m', type=int, default=4)
    parser.add_argument('--bits', type=int, default=1)
    parser.add_argument('--a', type=float, default=.55)
    parser.add_argument('--u', type=float, default=1.)
    parser.add_argument('--phi', type=float, default=math.pi)
    parser.add_argument('--L', type=int, default=1)
    parser.add_argument('--masks', nargs='+', type=int)
    parser.add_argument('--boundary', nargs='+', type=int)
    parser.add_argument('--no-edges', dest='edges', action='store_false')
    args = vars(parser.parse_args())
    if args.pop('save'):
        build()
    else:
        print(circuit(**args), end='')
