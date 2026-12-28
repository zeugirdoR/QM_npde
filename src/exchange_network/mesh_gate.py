"""OpenQASM 2, arbitrary ordered partial exchanges on initially independent registers.

X contains real unit amplitude rows. Each (i, j, a) is a chronological
whole-register pulse with angle a in radians. Register zero is measured.
"""
from itertools import combinations
from operator import index
from pathlib import Path
import numpy as np
import cut_gate
import network_gate


def counts(m, L, E, dephased=False):
    """Logical counts for L+1 loaded registers and E exchanges."""
    m, L, E = index(m), index(L), index(E)
    if m<1 or L<1 or E<0:
        raise ValueError('Require m>=1, L>=1 and E>=0')
    D = 1<<m
    cx = (D-2)*(L+1) + 2*m*E
    ccx = m*E*(1 if dephased else 2)
    out = dict(width=m*(L+1)+(E if dephased else int(E>0)),
               ry=(D-1)*(L+1)+(E if dephased else 0), cx_equiv=cx+6*ccx)
    if cx:
        out['cx'] = cx
    if ccx:
        out['ccx'] = ccx
    if E and not dephased:
        out.update(h=4*E,rz=E)
    return out


def compile_qasm(X, edges, dephased=False):
    X = np.asarray(X)
    if (X.ndim!=2 or X.shape[0]<2 or X.shape[1]<2 or X.shape[1]&(X.shape[1]-1)
            or not np.isrealobj(X)):
        raise ValueError('Expect two or more real rows of size 2**m')
    X = X.astype(float)
    if not np.isfinite(X).all() or max(abs(np.linalg.norm(X,axis=1)-1))>1.e-9:
        raise ValueError('Require finite unit vectors')
    m, L = X.shape[1].bit_length()-1,len(X)-1
    edges = [(index(i),index(j),float(a)) for i,j,a in edges]
    if any(i==j or not 0<=i<=L or not 0<=j<=L or not np.isfinite(a) for i,j,a in edges):
        raise ValueError('Need distinct valid vertices and a finite real angle per edge')
    gates=[]
    for i,x in enumerate(X):
        gates.extend(network_gate._loader(x,i*m))
    for e,(i,j,a) in enumerate(edges):
        flag = m*(L+1)+(e if dephased else 0)
        wrap = [('cx',j*m+k,i*m+k) for k in range(m)]
        core = [('ccx',flag,i*m+k,j*m+k) for k in range(m)]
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
    width = counts(m,L,len(edges),dephased)['width']
    lines = ['OPENQASM 2.0;', 'include "qelib1.inc";',
             f'qreg q[{width}];', f'creg c[{m}];']
    for name,*args in gates:
        if name in ('ry','rz'):
            name += f'({args.pop(0):.17e})'
        lines.append(name+' '+','.join(f'q[{i}]' for i in args)+';')
    lines += [f'measure q[{i}] -> c[{i}];' for i in range(m)]
    return '\n'.join(lines)+'\n'


def write(path, X, edges, dephased=False):
    """Save an OpenQASM 2 program and return an inventory of the emitted gates."""
    program = compile_qasm(X,edges,dephased)
    Path(path).write_text(program)
    return cut_gate.inventory(program)


def _reference(X, edges, dephased):
    """Full global density matrix with axis permutations. Trace only after the last edge."""
    N,D=X.shape
    psi=np.array([1.])
    for x in X:
        psi=np.kron(psi,x)
    R=np.outer(psi,psi).astype(complex).reshape((D,)*(2*N))
    for i,j,a in edges:
        c,s=np.cos(a),np.sin(a)
        left=R.swapaxes(i,j)
        right=R.swapaxes(N+i,N+j)
        y=c*c*R+s*s*left.swapaxes(N+i,N+j)
        if not dephased:
            y+=1j*c*s*(right-left)
        R=y
    return np.trace(R.reshape(D,D**(N-1),D,-1),axis1=1,axis2=3)


def check():
    rng=np.random.default_rng(770163)
    errors, leaks, order=[],[],[]
    for m,N in [(1,3),(1,4),(1,5),(2,3),(2,4)]:
        for k in range(3):
            X=rng.standard_normal((N,1<<m))
            if k==0:
                X=abs(X)
            X/=np.linalg.norm(X,axis=1,keepdims=True)
            pairs=list(combinations(range(N),2))
            rng.shuffle(pairs)
            if k==2:
                pairs.extend([(1,0),(N-1,1)])
            edges=[(i,j,rng.uniform(-1.8,1.8)) for i,j in pairs]
            for mode in (False,True):
                program=compile_qasm(X,edges,mode)
                assert cut_gate.inventory(program)==counts(m,N-1,len(edges),mode)
                result,leak=network_gate._raw_qasm(program)
                R=_reference(X,edges,mode)
                errors.append(float(np.max(abs(R-result))))
                if not mode:
                    leaks.append(leak)
                    reverse=_reference(X,edges[::-1],False)
                    order.append(float(.5*np.sum(abs(np.diag(reverse-R)))))
    print('Full-wire replay vs global density matrix, circuits and max hub matrix error',len(errors),max(errors))
    print('Coherent flag, max final probability of one',len(leaks),max(leaks))
    print('Largest hub TV change on reversing the tested coherent schedules',max(order))
    assert max(errors)<1e-11 and max(leaks)<1e-20 and max(order)>1e-3
    print('All',len(errors),'serialized gate inventories agree with formula')


if __name__=='__main__':
    check()
