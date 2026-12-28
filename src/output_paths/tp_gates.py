"""Independent real state loaders and paired Droplet rotations, OpenQASM 2.

Run python3 tp_gates.py to replay and verify the saved witnesses. NumPy only.
The compiler has no target-overlap, density or estimator oracle.
"""
import json
import math
from operator import index
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
HEADER = ['OPENQASM 2.0;', 'include "qelib1.inc";']


def _bits(D):
    D = index(D)
    if D < 2 or D & (D - 1):
        raise ValueError("D must be a power of two >= 2")
    return D.bit_length() - 1


def _unit(v, D=None):
    a = np.asarray(v)
    if a.ndim != 1 or np.iscomplexobj(a) or D is not None and len(a) != D:
        raise ValueError("Expected real vector of the indicated length")
    a = np.asarray(a, dtype=float)
    if not abs(float(a @ a) - 1) <= 1.e-11:
        raise ValueError("Vector must be finite and normalized")
    return a


def _mux(t, controls, angles):
    """Uniformly controlled Ry. The first control is the low address bit."""
    angles = np.array(angles, dtype=float, copy=True)
    L = len(angles)
    if L != 1 << len(controls):
        raise ValueError("Incorrect multiplexer width")
    if L == 1:
        return [('ry', angles[0], t)]
    # Inverse Walsh transform followed by a closed Gray cycle of control flips.
    for k in range(len(controls)):
        s = angles.reshape(-1, 2, 1 << k)
        x, y = s[:, 0], s[:, 1]
        x[:], y[:] = x + y, x - y
    angles /= L
    gates = []
    g = 0
    for j in range(1, L + 1):
        i = j % L
        h = i ^ (i >> 1)
        gates.extend((('ry', angles[g], t), ('cx', controls[(g ^ h).bit_length()-1], t)))
        g = h
    return gates


def _collapse(v, keep_zero=False, companion=None):
    """Decode v by pairwise real rotations. Optionally preserve |0> exactly."""
    m = _bits(len(v))
    v = v.copy()
    gates = []
    for k in range(m - int(keep_zero)):
        x = v[::2 << k]
        y = v[1 << k::2 << k]
        a = -2 * np.arctan2(y, x)
        if keep_zero:
            a[0] = 0.0
        gates.extend(_mux(k, range(k+1, m), a))
        if companion is not None:
            block = companion.reshape(-1, 2, 1 << k)
            p, q = block[:, 0], block[:, 1]
            c, s = np.cos(a[:, None]/2), np.sin(a[:, None]/2)
            p[:], q[:] = c*p - s*q, s*p + c*q
        # Store the next leading amplitudes. In the protected case the
        # skipped pairs stay at one-hot addresses for the final reduction.
        start = int(keep_zero)
        x[start:] = np.hypot(x[start:], y[start:])
        y[start:] = 0.
    if keep_zero:
        for j in range(1, m):
            # R on |1> and |2^j> only within the single-excitation sector.
            # Other occupied subspaces of this decoder need not be fixed.
            a = -2 * math.atan2(v[1 << j], v[1])
            gates += [('cx', j, 0)] + _mux(j, [0], [0., a]) + [('cx', j, 0)]
            v[1] = np.hypot(v[1], v[1 << j])
    return gates


def _inverse(gates):
    return [(op, -a if op == 'ry' else a, k) for op, a, k in reversed(gates)]


def _shift(gates, offset):
    return [(op, a + offset if op == 'cx' else a, k + offset) for op, a, k in gates]


def _pair(r, u, theta, phi):
    """Synthesize one interaction. This function never receives the B sample."""
    m = _bits(len(r))
    u = _unit(u, len(r)).copy()
    if abs(float(r @ u)) > 1.e-11 or not np.isfinite([theta, phi]).all():
        raise ValueError("Require u perpendicular to r and finite angles")
    basis = _collapse(r, companion=u)
    # This second pass fixes |0> and sends the companion to |1>.
    # With m=1 its sign can be negative. Both banks acquire the same sign.
    basis += _collapse(u, keep_zero=True)
    both = basis + _shift(basis, m)
    # q[0] holds A0 and q[m] will hold A0 XOR B0. Rotate A0 only
    # when the two higher-bit spectator strings are both zero.
    parity = [('cx', 0, m)]
    if m <= 2:
        flag = []
        ctrls = [m] + list(range(1, m)) + list(range(m+1, 2*m))
        start = 0
    else:
        z = np.zeros(1 << (m-1))
        z[0] = np.pi
        flag = _mux(2*m, range(1, m), z)
        ctrls = list(range(m, 2*m+1))
        start = 1 << m
    a = np.zeros(1 << len(ctrls))
    a[start:start+2] = [2*phi, 2*theta]
    core = parity + _mux(0, ctrls, a) + parity
    return both + flag + core + _inverse(flag) + _inverse(both)


def counts(D, E):
    """Exact unoptimized resource counts for dimension per register D, E edges."""
    m = _bits(D)
    E = index(E)
    if E < 0:
        raise ValueError("Edge count cannot be negative")
    L = D*D//2 if m <= 2 else 3*D
    ry = 2*(D-1) + E*(4*(2*D+2*m-5)+L)
    cx = 2*(D-2) + E*(4*(2*D+4*m-8)+L+2)
    return dict(width=2*m+int(m >= 3 and E > 0), cx=cx, cx_equiv=cx, ry=ry)


def compile_qasm(r, b, edges):
    """Compile |r> on low bits A, |b> on B, then (u,theta,phi) edges in order."""
    r = _unit(r)
    D = len(r)
    m = _bits(D)
    b = _unit(b, D)
    edges = list(edges)
    n = counts(D, len(edges))['width']
    lines = HEADER + [f'qreg q[{n}];', f'creg c[{m}];']

    def emit(gates):
        for op, a, k in gates:
            if op == 'cx':
                lines.append(f'cx q[{a}],q[{k}];')
            else:
                lines.append(f'ry({a:.17e}) q[{k}];')

    emit(_inverse(_collapse(r)))
    emit(_shift(_inverse(_collapse(b)), m))
    for u, theta, phi in edges:
        emit(_pair(r, u, float(theta), float(phi)))
    lines.extend(f'measure q[{i}] -> c[{i}];' for i in range(m))
    return '\n'.join(lines)+'\n'


def inventory(text):
    lines = text.splitlines()
    n = int(re.fullmatch(r'qreg q\[(\d+)\];', lines[2]).group(1))
    cx = sum(z.startswith('cx ') for z in lines)
    return dict(width=n, cx=cx, cx_equiv=cx, ry=sum(z.startswith('ry(') for z in lines))


def write(path, r, b, edges):
    text = compile_qasm(r, b, edges)
    Path(path).write_text(text)
    return inventory(text)


def _program(text):
    lines = text.splitlines()
    if lines[:2] != HEADER:
        raise ValueError("Invalid header")
    n = int(re.fullmatch(r'qreg q\[(\d+)\];', lines[2]).group(1))
    m = int(re.fullmatch(r'creg c\[(\d+)\];', lines[3]).group(1))
    if m < 1 or n not in (2*m, 2*m+1) or n > 21:
        raise ValueError("Invalid width or dense replay exceeds 21 qubits")
    if lines[-m:] != [f'measure q[{i}] -> c[{i}];' for i in range(m)]:
        raise ValueError("Measurement must keep every outcome on A")
    return n, m, lines[4:-m]


def _run(n, lines, initial=None):
    v = np.zeros(1 << n)
    if initial is not None:
        v[:len(initial)] = initial
    else:
        v[0] = 1.
    for line in lines:
        if line.startswith('cx '):
            i, j = map(int, re.fullmatch(r'cx q\[(\d+)\],q\[(\d+)\];', line).groups())
            if i == j or max(i, j) >= n:
                raise ValueError("Invalid CX")
            t = v.reshape([2]*n)
            ix = [slice(None)]*n
            ix[n-i-1] = 1
            ix[n-j-1] = 0
            jx = ix.copy()
            jx[n-j-1] = 1
            x, y = tuple(ix), tuple(jx)
            t[x], t[y] = t[y].copy(), t[x].copy()
        else:
            a, k = re.fullmatch(r'ry\(([^)]+)\) q\[(\d+)\];', line).groups()
            k, h = int(k), float(a)/2
            if k >= n or not math.isfinite(h):
                raise ValueError("Invalid Ry")
            block = v.reshape(-1, 2, 1 << k)
            p, q = block[:, 0], block[:, 1]
            c, s = math.cos(h), math.sin(h)
            p[:], q[:] = c*p - s*q, s*p + c*q
    return v


def replay_state(text):
    """Full real premeasurement state in little-endian order."""
    n, _, lines = _program(text)
    return _run(n, lines)


def replay(text):
    """Unconditional probabilities for all A outcomes. No renormalization."""
    n, m, lines = _program(text)
    v = _run(n, lines)
    return (v.reshape(-1, 1 << m)**2).sum(axis=0)


def _reference(M, r, edges):
    """Independent rank-two sector update. Only used in tests."""
    M = M.copy()
    for u, theta, phi in edges:
        for a, x, y in [(theta, np.outer(r,u), np.outer(u,r)),
                        (phi, np.outer(r,r), np.outer(u,u))]:
            w, z = (M*x).sum(), (M*y).sum()
            c, s = math.cos(a)-1., math.sin(a)
            M += (c*w-s*z)*x + (s*w+c*z)*y
    return M


def _norm(a):
    return a/np.linalg.norm(a)


def check():
    rng = np.random.default_rng(226093)
    errs, leak, marginal, general, dephasing = [], [], [], [], []
    for D in [2, 4, 8, 16, 32]:
        for t in range(6):
            r = _norm(rng.normal(size=D)) if t else np.eye(D)[D-1]
            b = _norm(rng.normal(size=D)) if t else np.eye(D)[0]
            edges = []
            for _ in range(t):
                u = rng.normal(size=D)
                u = _norm(u - (r @ u)*r)
                edges.append((u, *rng.uniform(-2., 2., 2)))
            program = compile_qasm(r, b, edges)
            assert inventory(program) == counts(D, len(edges))
            state = replay_state(program)
            M = _reference(np.outer(r, b), r, edges)
            errs.append(float(np.max(np.abs(state[:D*D]-M.T.ravel()))))
            leak.append(float(np.linalg.norm(state[D*D:])))
            marginal.append(float(np.max(np.abs(replay(program)-(M*M).sum(axis=1)))))
            # A single fair sign for every edge realizes dephasing of A
            # between span(r) and its orthogonal complement at the output.
            Mr = np.outer(r, r @ M)
            incoherent = (Mr**2 + (M-Mr)**2).sum(axis=1)
            mirror = compile_qasm(r,b,[(u,-t0,-f0) for u,t0,f0 in edges])
            mean = (replay(mirror) + replay(program))/2
            dephasing.append(float(np.max(np.abs(mean-incoherent))))
            # Test the entire interaction on arbitrary entangled inputs and
            # check exact independence of its gate strings from the B loader.
            n, m, lines = _program(program)
            cut = 2*(2*D-3)
            assert lines[cut:] == _program(compile_qasm(r, -b, edges))[2][cut:]
            assert lines[:cut//2] == _program(compile_qasm(r, -b, edges))[2][:cut//2]
            assert lines[cut//2:cut] == _program(compile_qasm(-r, b, edges))[2][cut//2:cut]
            A = _norm(rng.normal(size=(D,D)))
            v = _run(n, lines[cut:], A.T.ravel())
            expected = _reference(A, r, edges)
            general.append(float(np.linalg.norm(v[:D*D]-expected.T.ravel()) + np.linalg.norm(v[D*D:])))
    stats = dict(programs=len(errs), max_amplitude_error=max(errs), max_flag_leakage_norm=max(leak),
                 max_A_probability_error=max(marginal), max_arbitrary_input_error=max(general),
                 max_dephasing_probability_error=max(dephasing))
    assert max(max(errs), max(leak), max(marginal), max(general), max(dephasing)) < 2.e-12
    print(json.dumps(stats, indent=2))
    return stats


def witness(save=False):
    """Save/replay opposite B samples with fixed gates and a multiedge example."""
    data = {}
    def record(name, r, b, edges):
        program = compile_qasm(r, b, edges)
        file = HERE / ('tp_witness_'+name+'.qasm')
        if save:
            file.write_text(program)
        saved = file.read_text()
        # Permit least-significant-bit differences between math libraries.
        assert inventory(saved) == counts(len(r), len(edges))
        p = replay(saved)
        M = _reference(np.outer(r, b), r, edges)
        np.testing.assert_allclose(replay_state(saved)[:len(r)**2], M.T.ravel(), atol=2.e-13, rtol=0.)
        np.testing.assert_allclose(p, replay(program), atol=2.e-13, rtol=0.)
        data[name] = dict(r=r.tolist(), b=b.tolist(), edges=[[u.tolist(),t,f] for u,t,f in edges],
                          gates=inventory(saved), probabilities=p.tolist())
        return p

    r, u = _norm(np.array([1.,1.])), _norm(np.array([1.,-1.]))
    theta = np.pi/8
    for tag, count in [('plus', [4,1]), ('minus', [1,4])]:
        b = _norm(np.sqrt(count))
        p = record(tag, r, b, [(u,theta,0.)])
        opposite = replay(compile_qasm(r,b,[(u,-theta,0.)]))
        h, z = b @ r, b @ u
        predicted = r*r + 2*h*z*np.sin(theta)*r*u
        np.testing.assert_allclose(p, predicted, atol=1.e-13, rtol=0.)
        np.testing.assert_allclose((p+opposite)/2, r*r, atol=1.e-13, rtol=0.)
        def ignorance(q):
            return 4.*(1.-b@np.sqrt(q))
        assert ignorance(p) < ignorance(r*r) < ignorance(opposite)
        e = 1.e-5
        derivative = (replay(compile_qasm(r,b,[(u,e,0.)]))-replay(compile_qasm(r,b,[(u,-e,0.)])))/(2*e)
        np.testing.assert_allclose(derivative, 2*h*z*r*u, atol=1.e-9, rtol=0.)
        data[tag].update(counts_B=count, d_probability=derivative.tolist(), sign_averaged=((p+opposite)/2).tolist(),
                         I_before=ignorance(r*r), I_after=ignorance(p), I_reversed=ignorance(opposite))
        print(tag, 'A probabilities', p, 'slope', derivative)
    assert (HERE/'tp_witness_plus.qasm').read_text().splitlines()[6:] == (HERE/'tp_witness_minus.qasm').read_text().splitlines()[6:]
    r = _norm(np.ones(16))
    b = _norm(np.sqrt(np.arange(1., 17.)))
    u = np.tile([1.,-1.],8)/4
    v = np.tile([1.,1.,-1.,-1.],4)/4
    edges = [(u,.32,.11), (_norm(u+v),.24,-.13), (v,-.16,.08)]
    p = record('overlap', r, b, edges)
    rev = replay(compile_qasm(r,b,edges[::-1]))
    data['overlap']['TV_order_reversal'] = float(.5*np.abs(p-rev).sum())
    assert data['overlap']['TV_order_reversal'] > 1.e-6
    print('overlap', data['overlap']['gates'], 'TV order effect', data['overlap']['TV_order_reversal'])
    path = HERE/'tp_witness.json'
    if save:
        path.write_text(json.dumps(data, indent=2)+'\n')
    def compare(a,b):
        if isinstance(a,dict):
            assert a.keys() == b.keys()
            for k in a:
                compare(a[k], b[k])
        elif isinstance(a,list):
            assert len(a) == len(b)
            for x,y in zip(a,b):
                compare(x,y)
        else:
            assert abs(a-b) < 1.e-9
    compare(data,json.loads(path.read_text()))


if __name__ == '__main__':
    check()
    witness('--save' in sys.argv)
