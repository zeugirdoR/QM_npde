"""Two-level Droplets, noncommuting pair rotations and real two-column readout.

Use write(path,X,alpha,edges), compile_qasm(X,alpha,edges), counts(m,N,E).
X[0] and X[1] are real orthonormal amplitude rows. Entry alpha[i] is the
initial half-angle for logical site i. Edges contain ordered (i,j,a,b).
Only NumPy and the Python standard library are required.
"""
from collections import Counter
from functools import lru_cache
import itertools
from operator import index
from pathlib import Path
import re
import numpy as np


@lru_cache(None)
def _gray(n):
    x = np.arange(n)
    return x ^ (x >> 1)


def _mux_angles(angles):
    """Walsh transform in cyclic Gray order. Input lists physical Ry angles."""
    z = np.array(angles, dtype=float, copy=True)
    stride = 1
    while stride < z.size:
        block = z.reshape(-1,2*stride)
        u,v = block[:,:stride].copy(),block[:,stride:].copy()
        block[:,:stride] = u+v
        block[:,stride:] = u-v
        stride *= 2
    return z[_gray(z.size)]/z.size


def bind(X):
    """Cached decoder template parameters in chronological order, all Ry for m>=2.

    At m=1 the first gate is Rz and the second Ry. The phase encodes orientation.
    """
    X = np.asarray(X)
    if (X.ndim!=2 or len(X)!=2 or X.shape[1]<2 or X.shape[1]&(X.shape[1]-1)
            or not np.isrealobj(X)):
        raise ValueError('Expected a real 2 by 2**m array, m>=1')
    X = np.asarray(X,dtype=float)
    if not np.isfinite(X).all() or np.max(abs(X@X.T-np.eye(2)))>1e-9:
        raise ValueError('The two rows must be finite and orthonormal')
    m = X.shape[1].bit_length()-1
    if m==1:
        return np.array([np.pi if np.linalg.det(X)<0 else 0.,2*np.arctan2(X[0,1],X[0,0])])

    # Inverse preparation of e clears successive low bits. Apply this same
    # sequence to t, now a vector orthogonal to address zero.
    e,v = X[0],X[1].copy()
    first = []
    for j in range(m):
        a,b = e[::2],e[1::2]
        u = np.arctan2(b,a)
        first.append(_mux_angles(2*u))
        c,s = np.cos(u)[:,None],np.sin(u)[:,None]
        M = v.reshape(-1,2,1<<j)
        w0,w1 = M[:,0].copy(),M[:,1].copy()
        M[:,0] = c*w0+s*w1
        M[:,1] = c*w1-s*w0
        e = np.hypot(a,b)

    # A multiplexed rotation on bit 0 maps each odd address to a pair.
    # Pair zero stays unchanged, so |0> is fixed. Keep the sign of v[1].
    pair = 2*np.arctan2(-v[::2],v[1::2])
    pair[0] = 0.
    odd = np.hypot(v[::2],v[1::2])
    odd[0] = v[1]

    # Prepare the signed odd-address vector only when bit zero is set.
    second = []
    for j in range(1,m):
        a,b = odd[::2],odd[1::2]
        angles = np.zeros(2*len(a))
        angles[1::2] = 2*np.arctan2(b,a)
        second.append(_mux_angles(angles))
        odd = np.hypot(a,b)
    return np.concatenate([*reversed(second),_mux_angles(pair),*reversed(first)])


def _decoder(m,params):
    if m==1:
        return [('rz',params[0],0),('ry',params[1],0)]
    layout = [(j,[0,*range(j+1,m)]) for j in range(m-1,0,-1)]
    layout.append((0,list(range(1,m))))
    layout.extend((j,list(range(j+1,m))) for j in range(m-1,-1,-1))
    i = 0
    gates = []
    for target,controls in layout:
        n = 1<<len(controls)
        for k in range(n):
            gates.append(('ry',params[i],target))
            i += 1
            if n>1:
                # The changed Gray bit is ctz(k+1) except for cycle closure.
                t = ((k+1)&-(k+1)).bit_length()-1 if k<n-1 else len(controls)-1
                gates.append(('cx',controls[t],target))
    assert i==len(params)
    return gates


def counts(m,N,E):
    """Exact gate inventory for the unsimplified program, excluding measurements."""
    m,N,E = index(m),index(N),index(E)
    if m<1 or N<1 or E<0:
        raise ValueError('Need m,N>=1 and E>=0')
    D = 1<<m
    cx = 2*E+(5*D//2-4 if m>1 else 0)
    ry = N+4*E+(5*D//2-3 if m>1 else 1)
    out = dict(width=N+m-1,ry=ry,cx_equiv=cx)
    if cx:
        out['cx'] = cx
    if m==1:
        out['rz'] = 1
    return out


def randomized(edges,rng):
    """One independent preselected sign per interaction, shared by its two angles."""
    return [(i,j,sgn*a,sgn*b) for i,j,a,b in edges
            for sgn in [int(2*rng.integers(2)-1)]]


def compile_qasm(X,alpha,edges):
    """Emit OpenQASM 2. The measured integer has its least significant bit in c[0]."""
    pars = bind(X)
    m = np.asarray(X).shape[1].bit_length()-1
    alpha = np.asarray(alpha)
    if alpha.ndim!=1 or len(alpha)<1 or not np.isrealobj(alpha) or not np.isfinite(alpha).all():
        raise ValueError('Supply a nonempty vector of real initial half-angles')
    N = len(alpha)
    ids = [0,*range(m,m+N-1)]
    gates = [('ry',2*float(a),wire) for a,wire in zip(alpha,ids,strict=True)]
    for i,j,a,b in edges:
        i,j,a,b = index(i),index(j),float(a),float(b)
        if not(0<=i<N and 0<=j<N and i!=j and np.isfinite([a,b]).all()):
            raise ValueError('Invalid ordered pulse')
        u,v = ids[i],ids[j]
        gates.extend([('ry',-np.pi/2,u),('cx',u,v),('ry',a+b,u),('ry',a-b,v),
                      ('cx',u,v),('ry',np.pi/2,u)])
    gates.extend(_decoder(m,pars))
    lines = ['OPENQASM 2.0;', 'include "qelib1.inc";',
             f'qreg q[{N+m-1}];', f'creg c[{m}];']
    for name,*args in gates:
        if name in ('ry','rz'):
            name += f'({args.pop(0):.17e})'
        lines.append(name+' '+','.join(f'q[{i}]' for i in args)+';')
    lines.extend(f'measure q[{i}] -> c[{i}];' for i in range(m))
    return '\n'.join(lines)+'\n'


def inventory(program):
    lines = program.splitlines()
    width = int(re.fullmatch(r'qreg q\[(\d+)\];',lines[2]).group(1))
    m = int(re.fullmatch(r'creg c\[(\d+)\];',lines[3]).group(1))
    c = Counter(row.split()[0].split('(')[0] for row in lines[4:-m])
    return dict(c,width=width,cx_equiv=c['cx'])


def write(path,X,alpha,edges):
    """Write the complete standalone circuit and return its logical inventory."""
    text = compile_qasm(X,alpha,edges)
    Path(path).write_text(text)
    return inventory(text)


def replay(program):
    """Independent all-wire simulation of the serialized gates. For small tests only."""
    lines = program.splitlines()
    assert lines[:2]==['OPENQASM 2.0;', 'include "qelib1.inc";']
    n = int(re.fullmatch(r'qreg q\[(\d+)\];',lines[2]).group(1))
    m = int(re.fullmatch(r'creg c\[(\d+)\];',lines[3]).group(1))
    if n>19:
        raise ValueError('Use up to 19 wires for full-state replay')
    assert lines[-m:]==[f'measure q[{j}] -> c[{j}];' for j in range(m)]
    ids = np.arange(1<<n)
    psi = np.zeros(len(ids),complex)
    psi[0] = 1.
    for line in lines[4:-m]:
        gate,wires = line[:-1].split()
        bits = [int(re.fullmatch(r'q\[(\d+)\]',w).group(1)) for w in wires.split(',')]
        assert max(bits)<n and len(set(bits))==len(bits)
        bit = 1<<bits[-1]
        if gate=='cx':
            assert len(bits)==2
            psi = psi[ids ^ (bit*((ids>>bits[0])&1))]
            continue
        assert len(bits)==1
        name,a = re.fullmatch(r'(ry|rz)\(([^)]+)\)',gate).groups()
        theta = float(a)/2
        c,s = np.cos(theta),np.sin(theta)
        U = np.array([[c,-s],[s,c]]) if name=='ry' else np.diag([c-1j*s,c+1j*s])
        left = ids[(ids&bit)==0]
        pair = np.stack([left,left+bit])
        psi[pair] = U@psi[pair]
    return psi.reshape(-1,1<<m).T


def _reference(X,alpha,edges):
    # Explicit logical tensor rotations, axes in logical order 0,1,...,N-1.
    state = np.array(1.)
    for v in alpha:
        state = np.multiply.outer(state,[np.cos(v),np.sin(v)])
    for i,j,a,b in edges:
        z = np.moveaxis(state,(i,j),(0,1))
        for k,t in enumerate((a,b)):
            p = z[0,k].copy()
            q = z[1,1-k].copy()
            z[0,k] = np.cos(t)*p-np.sin(t)*q
            z[1,1-k] = np.sin(t)*p+np.cos(t)*q
    axes = [0,*range(len(alpha)-1,0,-1)]
    return X.T@state.transpose(axes).reshape(2,-1)


def check():
    rng = np.random.default_rng(711658)
    errors,prob_errors = [],[]
    for m,N in [(1,1),(1,3),(2,3),(3,5),(4,6),(5,5),(6,4),(8,2)]:
        D = 1<<m
        for rep in range(8):
            X = np.linalg.qr(rng.normal(size=(D,2)),mode='reduced')[0].T
            if rep<4:
                X = np.eye(D)[[0,1 if rep<2 else D-1]]
            if rep in (1,3,5):
                X[1] *= -1.
            if rep==6:
                X = X[::-1]
            alpha = rng.uniform(-1.5,1.5,N)
            if rep<2:
                alpha *= 0.
            edges = [(i,j,*rng.uniform(-2.,2.,2)) for i,j in itertools.combinations(range(N),2)]
            rng.shuffle(edges)
            if N>=2:
                edges += [(1,0,.63,-.11),(0,1,0.,np.pi/2),(0,1,.9,0.)]
            text = compile_qasm(X,alpha,edges)
            assert inventory(text)==counts(m,N,len(edges))
            mat = replay(text)
            target = _reference(X,alpha,edges)
            phase = np.vdot(target,mat)
            errors.append(float(np.max(abs(mat-phase/abs(phase)*target))))
            prob_errors.append(float(np.max(abs(np.sum(abs(mat)**2,axis=1)-np.sum(target**2,axis=1)))))
    assert max(errors+prob_errors)<1e-11
    print('Serialized circuits and inventories checked',len(errors))
    print('Maximum all-wire amplitude discrepancy up to global phase',max(errors))
    print('Maximum address probability discrepancy',max(prob_errors))
    # Check the exact dephased one-site recurrence on all sign choices at small E.
    def trial(alpha,edges):
        N = len(alpha)
        values = []
        for signs in itertools.product((-1,1),repeat=len(edges)):
            G = [(i,j,a*s,b*s) for (i,j,a,b),s in zip(edges,signs,strict=True)]
            X = np.eye(2)
            psi = replay(compile_qasm(X,alpha,G))
            values.append(psi@psi.conj().T)
        x,z = np.sin(2*alpha),np.cos(2*alpha)
        for i,j,a,b in edges:
            r,s = np.cos(a+b)*np.cos(a-b),np.sin(a+b)*np.sin(a-b)
            z[i],z[j] = r*z[i]-s*z[j],r*z[j]-s*z[i]
            x[i] *= np.cos(a+b)
            x[j] *= np.cos(a-b)
        expected = .5*np.array([[1+z[0],x[0]],[x[0],1-z[0]]])
        return float(np.max(abs(np.mean(values,axis=0)-expected)))
    mean_errors = []
    for n in (2,3,5):
        for k in range(2):
            edges = [(*rng.choice(n,2,replace=False),*rng.uniform(-1.,1.,2)) for _ in range(5)]
            mean_errors.append(trial(rng.normal(size=n),edges))
    assert max(mean_errors)<1e-11
    print('Sign-averaged tests and total compiled sign instances',len(mean_errors),32*len(mean_errors))
    print('Maximum averaged single-site matrix discrepancy',max(mean_errors))


if __name__=='__main__':
    check()
