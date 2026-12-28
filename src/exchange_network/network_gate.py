"""OpenQASM 2 for hub and fresh-leaf whole-register partial exchanges.

Public interface: compile_qasm(X, angles, dephased=False), write(path, X,
angles, dephased=False), counts(m,L,dephased=False). X is an array of
unit real row vectors. The first row is the hub. Addresses are little endian.
Run this file to validate serialized circuits against an independent simulation.
"""
from operator import index
from pathlib import Path
import re
import numpy as np
import cut_gate


def _loader(x, base):
    """Load signed real x. Prefix rotations use norms, final rotations use signed pairs."""
    gates = cut_gate._prepare(x*x)
    if np.any(x < 0):
        # A final multiplexed Ry resolves each signed pair within its parent norm.
        # The first m-1 bits have already been prepared with nonnegative amplitudes.
        t = 2*np.arctan2(x[1::2], x[::2])
        n = len(t)
        stride = 1
        while stride < n:
            z = t.reshape(-1, 2*stride)
            a, b = z[:, :stride].copy(), z[:, stride:].copy()
            z[:, :stride], z[:, stride:] = a+b, a-b
            stride *= 2
        for i in range(n):
            k = (len(gates)-2*n+2*i) if n > 1 else len(gates)-1
            assert gates[k][0]=='ry' and gates[k][-1]==0
            gates[k] = ('ry', float(t[i^(i>>1)]/n), 0)
    return [(name, u if name=='ry' else u+base, v+base) for name,u,v in gates]


def counts(m, L, dephased=False):
    """Exact logical inventory of the supplied synthesis before simplification."""
    m, L = index(m), index(L)
    if min(m,L)<1:
        raise ValueError('Need at least one address bit and one leaf')
    D = 1 << m
    cx = (D-2)*(L+1) + 2*m*L
    ccx = m*L*(1 if dephased else 2)
    ry = (D-1)*(L+1) + (L if dephased else 0)
    out = dict(width=m*(L+1)+(L if dephased else 1), cx=cx, ccx=ccx, ry=ry,
               cx_equiv=cx+6*ccx)
    if not dephased:
        out.update(h=4*L, rz=L)
    return out


def compile_qasm(X, angles, dephased=False):
    """Compile an unconditional hub measurement after L pairwise interactions."""
    X, angles = np.asarray(X), np.asarray(angles)
    if (X.ndim!=2 or X.shape[0]<2 or X.shape[1]<2 or X.shape[1]&(X.shape[1]-1)
            or angles.shape!=(X.shape[0]-1,) or not np.isrealobj(X)
            or not np.isrealobj(angles)):
        raise ValueError('Expected real rows of size 2**m and one angle per leaf')
    X, angles = X.astype(float), angles.astype(float)
    if (not np.isfinite(angles).all() or not np.isfinite(X).all()
            or np.max(abs(np.linalg.norm(X,axis=1)-1))>1.e-9):
        raise ValueError('Require real unit vectors and finite angles')
    m, L = X.shape[1].bit_length()-1, len(angles)
    first_flag = m*(L+1)
    gates = _loader(X[0],0)
    for j,a in enumerate(angles, 1):
        base = j*m
        gates.extend(_loader(X[j],base))
        flag = first_flag+(j-1 if dephased else 0)
        # W C W is one controlled whole-register swap. W commutes with all
        # operations on the flag, so the middle W pair cancels in phase kickback.
        wrap = [('cx',base+k,k) for k in range(m)]
        core = [('ccx',flag,k,base+k) for k in range(m)]
        gates.extend(wrap)
        if dephased:
            gates.append(('ry',2*a,flag))
            gates.extend(core)
        else:
            label = [('h',flag)]+core+[('h',flag)]
            gates.extend(label)
            gates.append(('rz',2*a,flag))
            gates.extend(label[::-1])
        gates.extend(wrap[::-1])
    cost = counts(m,L,dephased)
    lines = ['OPENQASM 2.0;', 'include "qelib1.inc";',
             f'qreg q[{cost["width"]}];', f'creg c[{m}];']
    for name,*args in gates:
        if name in ('ry','rz'):
            name += f'({args.pop(0):.17e})'
        lines.append(name+' '+','.join(f'q[{i}]' for i in args)+';')
    lines += [f'measure q[{i}] -> c[{i}];' for i in range(m)]
    return '\n'.join(lines)+'\n'


def write(path, X, angles, dephased=False):
    """Write a complete program and return its logical inventory."""
    program = compile_qasm(X,angles,dephased)
    Path(path).write_text(program)
    return cut_gate.inventory(program)


def _reference(X, angles, dephased):
    """Reference simulation in the joint space of the hub and each new leaf."""
    D = X.shape[1]
    R = np.outer(X[0], X[0]).astype(complex)
    for x,a in zip(X[1:],angles,strict=True):
        z = np.kron(R, np.outer(x,x)).reshape(D,D,D,D)
        c, s = np.cos(a), np.sin(a)
        y = c*c*z + s*s*z.transpose(1,0,3,2)
        if not dephased:
            y += 1j*s*c*(z.swapaxes(2,3)-z.swapaxes(0,1))
        R = np.trace(y, axis1=1, axis2=3)
    return R


def _raw_qasm(program):
    """Independently replay all wires in the small serialized program, with no traces."""
    lines = program.splitlines()
    n = int(re.fullmatch(r'qreg q\[(\d+)\];',lines[2]).group(1))
    m = int(re.fullmatch(r'creg c\[(\d+)\];',lines[3]).group(1))
    assert n<=17
    assert lines[-m:]==[f'measure q[{i}] -> c[{i}];' for i in range(m)]
    psi = np.zeros(1<<n, complex)
    psi[0] = 1
    ids = np.arange(1<<n)
    for line in lines[4:-m]:
        g, wires = line[:-1].split()
        bits = list(map(int,re.findall(r'q\[(\d+)\]',wires)))
        mask = 1<<bits[-1]
        if g in ('cx','ccx'):
            ctrls = sum(1<<i for i in bits[:-1])
            psi = psi[ids ^ (mask*((ids&ctrls)==ctrls))]
        else:
            if g=='h':
                U = np.array([[1,1],[1,-1]])/np.sqrt(2)
            else:
                name, angle = re.fullmatch(r'(ry|rz)\(([^)]+)\)',g).groups()
                a = float(angle)/2
                c, s = np.cos(a), np.sin(a)
                U = np.array([[c,-s],[s,c]]) if name=='ry' else np.diag([c-1j*s,c+1j*s])
            idx = ids[(ids&mask)==0]
            pair = np.stack([idx, idx+mask])
            psi[pair] = U@psi[pair]
    mat = psi.reshape(-1,1<<m).T
    return mat@mat.conj().T, float(np.linalg.norm(psi[len(psi)//2:])**2)


def check():
    rng = np.random.default_rng(9330573)
    errors, leaks, long_errors = [], [], []
    for m,L in [(1,1),(1,4),(2,2),(2,4),(3,2),(4,2)]:
        D=1<<m
        for k in range(4):
            X = rng.standard_normal((L+1,D))
            a = rng.uniform(-2.4,2.4,L)
            if k==0:
                X = abs(X)
            if k==1:
                X[:] = X[0]
            if k==2:
                X = np.eye(D)[np.arange(L+1)%D]
                a[0] = np.pi/2
            X /= np.linalg.norm(X,axis=1,keepdims=True)
            for mode in [False,True]:
                p = compile_qasm(X,a,mode)
                assert cut_gate.inventory(p)==counts(m,L,mode)
                R, leak = _raw_qasm(p)
                errors.append(float(np.max(abs(R-_reference(X,a,mode)))))
                if not mode:
                    leaks.append(leak)
    for m,L in [(2,18),(3,11),(4,4)]:
        X = rng.standard_normal((L+1,1<<m))
        X /= np.linalg.norm(X,axis=1,keepdims=True)
        a = rng.uniform(-1.2,1.2,L)
        for mode in [False,True]:
            p = compile_qasm(X,a,mode)
            assert cut_gate.inventory(p)==counts(m,L,mode)
            q = cut_gate.qasm_law(p)
            long_errors.append(float(np.max(abs(q-_reference(X,a,mode).diagonal()))))
    print('Full-wire gate replay vs independent pair-density reference, max hub matrix error',len(errors),max(errors))
    print('Coherent flag, max final probability of one',len(leaks),max(leaks))
    print('Long serialized gate replay vs pair-density reference, max law error',len(long_errors),max(long_errors))
    assert max(errors+long_errors)<1e-11 and max(leaks)<1e-20
    print('All',len(errors)+len(long_errors),'serialized gate inventories agree with formula')


if __name__=='__main__':
    check()
