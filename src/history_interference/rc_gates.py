"""OpenQASM 2 implementation of coherent emission, history phases and recombination.

Compile using NumPy and the adjacent dy_gates.py and tp_gates.py. Reproduce
the ideal tests by running python3 rc_gates.py. Add --save to regenerate examples.
"""
from operator import index
from pathlib import Path
import json
import math
import sys
import numpy as np
import dy_gates as dy
import tp_gates as tp
from tp_gates import inventory, replay, replay_state

HERE = Path(__file__).resolve().parent


def counts(D, E, mask=0, flip_a=False, flip_b=False):
    """Exact literal gates, including the optional randomization controls."""
    m = tp._bits(D)
    mask = index(mask)
    if not 0 <= mask < D:
        raise ValueError("Mask must be a valid m-bit address")
    cost = dy.counts(D, E, m)
    phase = 2*mask.bit_count() + D*(bool(flip_a)+bool(flip_b))
    ry = cost['ry'] + 6*m-2 + phase
    cx = cost['cx'] + 5*m-2 + phase
    return dict(width=2*m+1, cx=cx, cx_equiv=cx, ry=ry)


def _suffix(r, beta, delta, gamma, eta, mask, flip_a, flip_b):
    D = len(r)
    m = tp._bits(D)
    # Reuse both sparse Haar transforms, the clean flag and the full signed
    # emission chain. The tail starts at the inverse D-way flag multiplexer.
    old = dy._suffix(r, beta, delta, m)
    size = len(dy._haar(r))
    pre, tail = 2*size, len(old)-size-2*D
    gates = old[:pre]
    # A conditional Ry(2 pi) is minus identity on *either* flag state.
    for flip, offset in ((flip_a,0),(flip_b,m)):
        if flip:
            angles = np.full(D,2*math.pi)
            angles[0] = 0.
            gates.extend(tp._mux(2*m, range(offset,offset+m), angles))
    gates.extend(old[pre:tail])
    for i in range(m):
        if mask & (1 << i):
            gates.extend(tp._mux(2*m, [m+i], [0.,2*math.pi]))
    # Unsigned inverse chain. Before step i, B[i-1] still holds the output
    # history on which the corresponding forward rotation was conditioned.
    for i in reversed(range(m)):
        if i:
            gates.extend(tp._mux(m+i,[m+i-1,2*m],[0.,0.,-2*gamma,-2*(gamma+eta)]))
        else:
            gates.extend(tp._mux(m,[2*m],[0.,-2*gamma]))
    # Ry(-pi/2) X Ry(pi/2) = Z. Mask and matched phases need no spare qubit.
    for i in range(m):
        gates.extend([('ry',math.pi/2,m+i), ('cx',i,m+i), ('ry',-math.pi/2,m+i)])
    return gates + old[tail:]


def compile_qasm(r,b,edges,beta,delta,gamma,eta,mask=0,flip_a=False,flip_b=False):
    """Prepare independent roots, interact, emit, recombine, measure all A bits."""
    r = tp._unit(r)
    D = len(r)
    m = tp._bits(D)
    edges = list(edges)
    mask = index(mask)
    beta, delta, gamma, eta = map(float, (beta,delta,gamma,eta))
    if not np.isfinite([2*beta,2*(beta+delta),2*gamma,2*(gamma+eta)]).all():
        raise ValueError("Invalid chain angles")
    n = counts(D,len(edges),mask,flip_a,flip_b)['width']
    src = tp.compile_qasm(r,b,edges).splitlines()
    lines = src[:-m]
    lines[2] = f'qreg q[{n}];'
    for op,a,k in _suffix(r,beta,delta,gamma,eta,mask,flip_a,flip_b):
        lines.append(f'cx q[{a}],q[{k}];' if op == 'cx' else f'ry({a:.17e}) q[{k}];')
    lines.extend(src[-m:])
    return '\n'.join(lines)+'\n'


def write(path,*args,**kwargs):
    text = compile_qasm(*args,**kwargs)
    Path(path).write_text(text)
    return inventory(text)


def _chain(D,base,increment):
    """Independent path product. Rows are output y, columns are input j."""
    y, j = np.arange(D)[:,None], np.arange(D)[None,:]
    V = np.ones((D,D))
    for i in range(tp._bits(D)):
        history = (y >> (i-1)) & 1 if i else 0
        angle = base + increment*history
        u, v = (y >> i)&1, (j >> i)&1
        V *= np.where(u == v,np.cos(angle),(u-v)*np.sin(angle))
    return V


def _walsh(D):
    return np.array([[1-2*((k&j).bit_count()&1) for j in range(D)] for k in range(D)])


def _parts(r,b,edges,beta,delta,gamma,eta,flip_a,flip_b):
    """Direct seed sector evolution and weighted Haar transform, then emission."""
    D = len(r)
    F = dy._dense_basis(r)
    W = _walsh(D)
    C = F @ tp._reference(np.outer(r,b),r,edges) @ F.T
    if flip_a:
        C[1:] *= -1
    if flip_b:
        C[:,1:] *= -1
    E, V = _chain(D,beta,delta), _chain(D,gamma,eta)
    # A sign reversal of each local angle is Z conjugation on that bit.
    # The previous-output controls commute with these diagonal factors.
    Y = ((C*W) @ E.T)*W
    Y[0] = C[0]
    return F,W,C,E,Y,V


def reference(r,b,edges,beta,delta,gamma,eta,mask=0,flip_a=False,flip_b=False):
    """Dense reference amplitudes. A is in cells and B remains in Haar coordinates."""
    F,W,_,_,Y,V = _parts(r,b,edges,beta,delta,gamma,eta,flip_a,flip_b)
    H = Y * W[mask]
    Z = (H @ V)*W
    Z[0] = H[0]
    return F.T @ Z


def _history_projection(r,b,edges,beta,delta,gamma,eta,flip_a=False,flip_b=False):
    """Explicitly project the intermediate history, sum all branches incoherently."""
    F,W,_,_,Y,V = _parts(r,b,edges,beta,delta,gamma,eta,flip_a,flip_b)
    p = np.zeros(len(r))
    for y in range(len(r)):
        Z = Y[:,y,None]*V[y]*W
        Z[0] = 0.
        Z[0,y] = Y[0,y]
        p += ((F.T @ Z)**2).sum(axis=1)
    return p


def _B_projection(r,b,edges,beta,delta,gamma,eta):
    """Explicit nonselective B-vacuum projection before emission."""
    F,W,C,E,_,V = _parts(r,b,edges,beta,delta,gamma,eta,False,False)
    p = np.zeros(len(r))
    for sl in (slice(0,1), slice(1,None)):
        X = np.zeros_like(C)
        X[:,sl] = C[:,sl]
        Y = ((X*W) @ E.T)*W
        Y[0] = X[0]
        Z = (Y @ V)*W
        Z[0] = Y[0]
        p += ((F.T @ Z)**2).sum(axis=1)
    return p


def _exchange_identity(r,b,edges,beta,delta,gamma,eta,mask=0,flip_a=False,flip_b=False):
    """Explicit one-vacuum formula specific to exchange-only seeds."""
    F,W,C,E,_,V = _parts(r,b,edges,beta,delta,gamma,eta,flip_a,flip_b)
    assert np.max(abs(C[1:,1:])) < 1.e-12
    Z = np.empty_like(C)
    Z[0] = C[0]*W[mask]
    for k in range(1,len(r)):
        Z[k] = C[k,0]*W[k]*(V.T @ (W[k^mask]*E[:,0]))
    return F.T @ Z


def _test(r,b,edges,beta,delta,gamma,eta,mask=0,flip_a=False,flip_b=False,text=None):
    args = r,b,edges,beta,delta,gamma,eta,mask,flip_a,flip_b
    D = len(r)
    if text is None:
        text = compile_qasm(*args)
    assert inventory(text) == counts(D,len(edges),mask,flip_a,flip_b)
    expected = reference(*args)
    state = replay_state(text)
    p = replay(text)
    errs = [np.max(abs(state[:D*D]-expected.T.ravel())), np.linalg.norm(state[D*D:]),
            np.max(abs(p-(expected**2).sum(axis=1))), abs(p.sum()-1.)]
    if all(phi == 0. for _,_,phi in edges):
        errs.append(np.max(abs(state[:D*D]-_exchange_identity(*args).T.ravel())))
    else:
        errs.append(0.)
    assert max(errs) < 4.e-12, errs
    return p,errs


def _norm(v):
    return v/np.linalg.norm(v)


def check():
    rng = np.random.default_rng(713270)
    records, deph, branch, bbranch = [], [], [], []
    for D in (2,4,8,16,32):
        for t in range(4):
            r,b = (_norm(rng.normal(size=D)) for _ in range(2))
            if t == 0:
                r = np.eye(D)[-1]
            edges = []
            for _ in range(t):
                u = rng.normal(size=D)
                edges.append((_norm(u-(u@r)*r),rng.uniform(-1.,1.),rng.uniform(-1.,1.) if t==3 else 0.))
            args = (r,b,edges,*rng.uniform(-1.,1.,4))
            for fa,fb in ((False,False),(True,False),(False,True),(True,True)):
                mask = int(rng.integers(D))
                text = compile_qasm(*args,mask,fa,fb)
                p,errs = _test(*args,mask,fa,fb,text=text)
                records.append(errs)
                # All gates after the B loader must be independent of b.
                alt = compile_qasm(r,b[::-1],*args[2:],mask,fa,fb)
                cut = 4+2*(2*D-3)
                assert text.splitlines()[cut:] == alt.splitlines()[cut:]
            if t in (2,3) and D <= 16:
                # Exact ensemble of every mask for this random seed.
                fa, fb = (t==2), (t==3)
                out = np.zeros(D)
                for mask in range(D):
                    out += replay(compile_qasm(*args,mask,fa,fb))/D
                deph.append(np.max(abs(out-_history_projection(*args,fa,fb))))
                # The A sign ensemble dephases vacuum vs all excited A modes.
                M = reference(*args)
                Mr = np.outer(r,r@M)
                target = (Mr**2+(M-Mr)**2).sum(axis=1)
                avg = (replay(compile_qasm(*args))+replay(compile_qasm(*args,flip_a=True)))/2
                branch.append(np.max(abs(target-avg)))
                bavg = (replay(compile_qasm(*args))+replay(compile_qasm(*args,flip_b=True)))/2
                bbranch.append(np.max(abs(_B_projection(*args)-bavg)))
    e = np.max(records,axis=0)
    assert max(max(deph),max(branch),max(bbranch)) < 4.e-12
    return dict(random_programs=len(records), history_ensembles=len(deph),
                max_amplitude_error=float(e[0]), max_flag_leakage_norm=float(e[1]),
                max_A_probability_error=float(e[2]), max_normalization_error=float(e[3]),
                max_exchange_formula_error=float(e[4]), max_history_dephasing_error=float(max(deph)),
                max_A_branch_dephasing_error=float(max(branch)),
                max_B_branch_dephasing_error=float(max(bbranch)))


def witnesses(save=False):
    results = {}
    for name,c1,c2,angles in (
        ('four',[5,2,1,3],[2,6,1,1],(.31,-.53,.39,.18)),
        ('eight',[2,3,7,1,4,2,1,3],[6,1,1,2,3,4,7,2],(-.44,.63,-.55,.23))):
        r,b = _norm(np.sqrt(c1)),_norm(np.sqrt(c2))
        D = len(r)
        x = np.arange(D)
        axes = [(-1.)**x,np.where(x%4<2,1.,-1.)+.5*(-1.)**x]
        edges = [(_norm(u-(u@r)*r),theta,0.) for u,theta in zip(axes,(.54,.37))]
        args = (r,b,edges,*angles)
        path = HERE/('rc_witness_'+name+'.qasm')
        if save:
            write(path,*args)
        text = path.read_text()
        p,_ = _test(*args,text=text)
        np.testing.assert_allclose(p,replay(compile_qasm(*args)),atol=3.e-13,rtol=0.)
        hist = np.mean([replay(compile_qasm(*args,mask)) for mask in range(D)],axis=0)
        np.testing.assert_allclose(hist,_history_projection(*args),atol=3.e-13,rtol=0.)
        aavg = (p+replay(compile_qasm(*args,flip_a=True)))/2
        bavg = (p+replay(compile_qasm(*args,flip_b=True)))/2
        seed = replay(tp.compile_qasm(r,b,edges))
        tv = lambda q: float(.5*np.abs(q-p).sum())
        assert min(tv(hist), tv(aavg), tv(bavg), tv(seed)) > 1.e-6
        results[name] = dict(counts_A=c1,counts_B=c2,r=r.tolist(),b=b.tolist(),
            edges=[[u.tolist(),theta,phi] for u,theta,phi in edges],
            beta=angles[0],delta=angles[1],gamma=angles[2],eta=angles[3],
            gates=inventory(text),probabilities=p.tolist(),history_dephased=hist.tolist(),
            A_dephased=aavg.tolist(),B_dephased=bavg.tolist(),seed=seed.tolist(),
            TV_history=tv(hist),TV_A=tv(aavg),TV_B=tv(bavg),TV_seed=tv(seed))
    path = HERE/'rc_witness.json'
    if save:
        path.write_text(json.dumps(results,indent=2)+'\n')
    def compare(x,y):
        if isinstance(x,dict):
            assert x.keys()==y.keys()
            for key in x:
                compare(x[key],y[key])
        elif isinstance(x,list):
            assert len(x)==len(y)
            for a,b in zip(x,y):
                compare(a,b)
        else:
            assert abs(x-y)<1.e-11
    compare(results,json.loads(path.read_text()))
    return results


if __name__ == '__main__':
    save = '--save' in sys.argv
    reports = [json.dumps(check(),indent=2)]
    for name,w in witnesses(save).items():
        reports.append(f"{name}: {w['gates']}, TV vs history dephasing {w['TV_history']:.10f}, "
                       f"vs A dephasing {w['TV_A']:.10f}, vs B dephasing {w['TV_B']:.10f}, "
                       f"vs seed {w['TV_seed']:.10f}")
    report = '\n'.join(reports)+'\n'
    if save:
        (HERE/'rc_witness_checks.txt').write_text(report)
    print(report,end='')
