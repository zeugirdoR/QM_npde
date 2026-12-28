"""OpenQASM 2 compiler for two-register interactions followed by a controlled B chain.

Run python3 dy_gates.py to verify the included programs against dynamic.Frame.
The compiler requires NumPy and tp_gates. Use --save to regenerate the examples.
"""
from operator import index
from pathlib import Path
import math
import json
import sys
import numpy as np
import tp_gates as tp
from tp_gates import inventory, replay, replay_state

HERE = Path(__file__).resolve().parent


def counts(D, E, L):
    """Literal, unoptimized gate inventory including both loaders and the chain."""
    m = tp._bits(D)
    E, L = index(E), index(L)
    if not 0 <= L <= m:
        raise ValueError("L must be an integer from zero through log2(D)")
    core = tp.counts(D, E)
    chain = 8*L - 4 if L else 0
    haar = m * (D//2)
    ry = core['ry'] + 3*haar + 2*D + chain
    cx = core['cx'] + 3*haar*(m > 1) + 2*D + chain
    return dict(width=2*m+1, cx=cx, cx_equiv=cx, ry=ry)


def _haar(r):
    """Weighted Haar analysis. Mix only block leaders, fixing every lower detail."""
    D = len(r)
    m = tp._bits(D)
    x = r.copy()
    gates = []
    for i in range(m):
        w = 1 << i
        lo, hi = x[::2*w], x[w::2*w]
        norms = np.hypot(lo, hi)
        controls = [k for k in range(m) if k != i]
        # In the control address, the i low bits must all be zero.
        angle = np.zeros(D//2)
        angle[::w] = np.where(norms > 0, -2*np.arctan2(hi,lo), 0.)
        gates += tp._mux(i, controls, angle)
        lo[:] = norms
    return gates


def _suffix(r, beta, delta, L):
    """Fixed conditional gates. B's training data do not enter this function."""
    m = tp._bits(len(r))
    F = _haar(r)
    angles = np.full(len(r), math.pi)
    angles[0] = 0.
    flag = tp._mux(2*m, range(m), angles)
    gates = F + tp._shift(F, m) + flag
    for i in range(L):
        # Multiplexer addresses list the low control first. The previous B
        # output is a coherent qubit, never a classical measurement.
        controls = [i] + ([m+i-1] if i else []) + [2*m]
        a = np.zeros(1 << len(controls))
        a[len(a)//2:len(a)//2+2] = [2*beta, -2*beta]
        if i:
            a[-2:] = [2*(beta+delta), -2*(beta+delta)]
        gates.extend(tp._mux(m+i, controls, a))
    return gates + tp._inverse(flag) + tp._inverse(F)


def compile_qasm(r, b, edges, beta, delta, L):
    """Prepare independent roots, apply chronological edges and the coherent chain."""
    r = tp._unit(r)
    D = len(r)
    m = tp._bits(D)
    edges = list(edges)
    beta, delta, L = float(beta), float(delta), index(L)
    if not np.isfinite([2*beta, 2*delta, 2*(beta+delta)]).all():
        raise ValueError("Invalid chain angles")
    n = counts(D, len(edges), L)['width']
    # Reuse the two independent loaders and interaction prefix verbatim.
    src = tp.compile_qasm(r, b, edges).splitlines()
    lines = src[:-m]
    lines[2] = f'qreg q[{n}];'
    for op, a, k in _suffix(r, beta, delta, L):
        if op == 'cx':
            lines.append(f'cx q[{a}],q[{k}];')
        else:
            lines.append(f'ry({a:.17e}) q[{k}];')
    lines.extend(src[-m:])
    return '\n'.join(lines)+'\n'


def write(path, r, b, edges, beta, delta, L):
    text = compile_qasm(r, b, edges, beta, delta, L)
    Path(path).write_text(text)
    return inventory(text)


def _dense_basis(r):
    """Form the sparse weighted Haar matrix from interval norms, independently."""
    D = len(r)
    F = np.eye(D)
    for i in range(tp._bits(D)):
        w = 1 << i
        for start in range(0, D, 2*w):
            left, right = slice(start,start+w), slice(start+w,start+2*w)
            x, y = (r[start], r[start+1]) if i == 0 else (
                np.linalg.norm(r[left]), np.linalg.norm(r[right]))
            z = math.hypot(x, y)
            if z == 0:
                continue
            c, s = x/z, y/z
            p, q = start, start+w
            F[p], F[q] = c*F[p]+s*F[q], c*F[q]-s*F[p]
    np.testing.assert_allclose(F@r, np.eye(D)[0], atol=1.e-13, rtol=0.)
    return F


def reference(r, b, edges, beta, delta, L):
    """Direct sector evolution and an independent sum over B input addresses."""
    D = len(r)
    M = np.outer(r, b)
    for u, theta, phi in edges:
        for a, x, y in ((theta,np.outer(r,u),np.outer(u,r)),
                        (phi,np.outer(r,r),np.outer(u,u))):
            p, q = np.sum(x*M), np.sum(y*M)
            c, s = math.cos(a), math.sin(a)
            M += ((c-1)*p-s*q)*x + (s*p+(c-1)*q)*y
    F = _dense_basis(r)
    X = F @ M @ F.T
    Y = X.copy()
    j = np.arange(D)[:,None]   # B output
    h = np.arange(D)[None,:]   # B input
    for k in range(1,D):
        W = ((j >> L) == (h >> L)).astype(float)
        for i in range(L):
            previous = (j >> (i-1)) & 1 if i else 0
            a = (1 - 2*((k >> i)&1)) * (beta + delta*previous)
            y, x = (j >> i)&1, (h >> i)&1
            W *= np.where(y == x, np.cos(a), (y-x)*np.sin(a))
        Y[k] = W @ X[k]
    return F.T @ Y


def _test(r, b, edges, beta, delta, L, text=None):
    D = len(r)
    if text is None:
        text = compile_qasm(r, b, edges, beta, delta, L)
    assert inventory(text) == counts(D,len(edges),L)
    expected = reference(r, b, edges, beta, delta, L)
    actual = replay_state(text)
    p = replay(text)
    errors = np.array([np.max(np.abs(actual[:D*D]-expected.T.ravel())),
                       np.linalg.norm(actual[D*D:]),
                       np.max(np.abs(p-(expected**2).sum(axis=1))),
                       abs(p.sum()-1.)])
    assert errors.max() < 3.e-12, errors
    return p, errors


def _norm(x):
    return x/np.linalg.norm(x)


def check():
    from dynamic import Frame
    frame_errors, gate_errors = [], []
    rng = np.random.default_rng(1392026)
    records = []
    for D in (2,4,8,16,32):
        m = tp._bits(D)
        for L in range(m+1):
            for E in (0,1,3):
                r, b = (_norm(rng.normal(size=D)) for _ in range(2))
                if E == 0:
                    r = np.eye(D)[D-1]
                # Check every column of both transforms against the model.
                frame = Frame(r)
                U = _dense_basis(r)
                frame_errors.append(max(np.max(abs(U.T-frame.apply(np.eye(D)))),
                                        np.max(abs(U-frame.apply(np.eye(D),inv=True)))))
                # Use untouched high address bits to label all input basis columns.
                for backwards in (False,True):
                    g = _haar(r)
                    if backwards:
                        g = tp._inverse(g)
                    ops = [f'cx q[{a}],q[{k}];' if op == 'cx' else f'ry({a:.17e}) q[{k}];'
                           for op,a,k in g]
                    matrix = tp._run(2*m,ops,np.eye(D).ravel()).reshape(D,D)
                    gate_errors.append(np.max(abs(matrix-frame.apply(np.eye(D),inv=backwards))))
                edges = []
                for _ in range(E):
                    u = rng.normal(size=D)
                    edges.append((_norm(u-(u@r)*r), *rng.uniform(-1.4,1.4,2)))
                beta, delta = rng.uniform(-1.4,1.4,2)
                text = compile_qasm(r,b,edges,beta,delta,L)
                p, errs = _test(r,b,edges,beta,delta,L,text)
                records.append(errs)
                # Changing the B sample can change only its own loader.
                alt = compile_qasm(r,b[::-1],edges,beta,delta,L)
                lines, other = text.splitlines(), alt.splitlines()
                begin, end = 4+2*D-3, 4+2*(2*D-3)
                assert lines[:begin] == other[:begin] and lines[end:] == other[end:]
                if L == 0 or E == 0:
                    np.testing.assert_allclose(p, tp.replay(tp.compile_qasm(r,b,edges)),
                                               rtol=0., atol=3.e-12)
    errs = np.max(records, axis=0)
    assert max(max(frame_errors), max(gate_errors)) < 2.e-13
    return dict(programs=len(records), max_frame_error=float(max(frame_errors)),
                max_gate_vs_Frame_apply=float(max(gate_errors)), max_amplitude_error=float(errs[0]),
                max_flag_leakage_norm=float(errs[1]), max_A_probability_error=float(errs[2]),
                max_normalization_error=float(errs[3]))


def witnesses(save=False):
    outputs = {}
    for name, a, c, beta, delta in (
        ('four', [5,2,1,3], [2,6,1,1], .31, -.53),
        ('eight', [2,3,7,1,4,2,1,3], [6,1,1,2,3,4,7,2], -.44, .63)):
        r, b = _norm(np.sqrt(a)), _norm(np.sqrt(c))
        D = len(r)
        L = tp._bits(D)
        x = np.arange(D)
        axes = [(-1.)**x, np.where(x%4<2,1.,-1.) + .5*(-1.)**x]
        edges = [(_norm(u - (u@r)*r),theta,phi)
                 for u,theta,phi in zip(axes,(.54,.37),(0.,0.))]
        args = r,b,edges,beta,delta,L
        path = HERE/('dy_witness_'+name+'.qasm')
        if save:
            write(path,*args)
        text = path.read_text()
        p, errs = _test(*args,text)
        np.testing.assert_allclose(p,replay(compile_qasm(*args)),atol=3.e-13,rtol=0.)
        p0 = replay(tp.compile_qasm(r,b,edges))
        p1 = replay(compile_qasm(r,b,edges,beta,0.,L))
        tv0, tv1 = .5*abs(p-p0).sum(), .5*abs(p-p1).sum()
        assert min(tv0,tv1) > 1.e-5
        outputs[name] = dict(counts_A=a, counts_B=c, r=r.tolist(), b=b.tolist(),
            edges=[[u.tolist(),theta,phi] for u,theta,phi in edges],
            beta=beta,delta=delta,L=L,gates=inventory(text),probabilities=p.tolist(),
            probabilities_no_chain=p0.tolist(), probabilities_delta_zero=p1.tolist(),
            TV_no_chain=float(tv0), TV_delta_zero=float(tv1))
    target = HERE/'dy_witness.json'
    if save:
        target.write_text(json.dumps(outputs,indent=2)+'\n')
    def compare(x,y):
        if isinstance(x,dict):
            assert x.keys() == y.keys()
            for key in x:
                compare(x[key],y[key])
        elif isinstance(x,list):
            assert len(x) == len(y)
            for a,b in zip(x,y):
                compare(a,b)
        else:
            assert abs(x-y)<1.e-11
    compare(outputs,json.loads(target.read_text()))
    return outputs


if __name__ == '__main__':
    save = '--save' in sys.argv
    records = [json.dumps(check(), indent=2)]
    for name,w in witnesses(save).items():
        records.append(f"{name}: {w['gates']}, TV vs no chain {w['TV_no_chain']:.10f}, "
                       f"TV vs delta=0 {w['TV_delta_zero']:.10f}")
    report = '\n'.join(records)+'\n'
    if save:
        (HERE/'dy_witness_checks.txt').write_text(report)
    print(report, end='')
