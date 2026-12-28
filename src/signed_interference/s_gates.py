"""Compile and verify real signed pair pulses with an unconditional common readout."""
from pathlib import Path
from operator import index
from itertools import combinations, product
import json
import re
import sys
import numpy as np


def counts(n,E):
    n,E=index(n),index(E)
    if n<1 or E<0:
        raise ValueError('Invalid register size or pulse count')
    return dict(width=n,cx=2*E,cx_equiv=2*E,ry=n+E)


def inventory(text):
    lines=text.splitlines()
    n=int(re.fullmatch(r'qreg q\[(\d+)\];',lines[2]).group(1))
    cx=sum(z.startswith('cx ') for z in lines)
    return dict(width=n,cx=cx,cx_equiv=cx,ry=sum(z.startswith('ry(') for z in lines))


def randomized(edges,rng):
    """Draw signs before execution. Call afresh for each repetition of the control."""
    return [(i,j,(2*int(rng.integers(2))-1)*a) for i,j,a in edges]


def compile_qasm(n,edges,x):
    """Vacuum, exp(-i a Y_i X_j) in order, then common tilt and X measurement."""
    n=index(n)
    x=float(x)
    if n<1 or not -1.<=x<=1.:
        raise ValueError('Require positive width and -1 <= x <= 1')
    out=['OPENQASM 2.0;','include "qelib1.inc";',f'qreg q[{n}];',f'creg c[{n}];']
    for i,j,a in edges:
        i,j,a=index(i),index(j),float(a)
        if not 0<=i<j<n or not np.isfinite(a):
            raise ValueError('Expected an ordered pair and finite angle')
        cx=f'cx q[{i}],q[{j}];'
        out.extend((cx,f'ry({2*a:.17e}) q[{i}];',cx))
    theta=np.arcsin(x)-np.pi/2
    out.extend(f'ry({theta:.17e}) q[{i}];' for i in range(n))
    out.extend(f'measure q[{i}] -> c[{i}];' for i in range(n))
    return '\n'.join(out)+'\n'


def write(path,n,edges,x):
    text=compile_qasm(n,edges,x)
    Path(path).write_text(text)
    return inventory(text)


def replay(text):
    """Replay this compiler's small OpenQASM 2 circuits directly in the bit basis."""
    lines=text.splitlines()
    if lines[:2]!=['OPENQASM 2.0;', 'include "qelib1.inc";']:
        raise ValueError('Unexpected program header')
    n=int(re.fullmatch(r'qreg q\[(\d+)\];',lines[2]).group(1))
    if not 1<=n<=20:
        raise ValueError('Dense replay requires 1..20 sites')
    if lines[3]!=f'creg c[{n}];' or lines[-n:]!=[f'measure q[{i}] -> c[{i}];' for i in range(n)]:
        raise ValueError('Unexpected measurement mapping')
    v=np.zeros(1<<n);v[0]=1.
    inds=np.arange(1<<n)
    for line in lines[4:-n]:
        if line.startswith('cx '):
            i,j=map(int,re.fullmatch(r'cx q\[(\d+)\],q\[(\d+)\];',line).groups())
            if i==j or max(i,j)>=n:raise ValueError('Invalid CX')
            v=v[inds^(((inds>>i)&1)<<j)]
        else:
            a,k=re.fullmatch(r'ry\(([^)]+)\) q\[(\d+)\];',line).groups()
            k=int(k);h=.5*float(a)
            if k>=n or not np.isfinite(h):raise ValueError('Invalid Ry')
            M=v.reshape(-1,2,1<<k);r,s=M[:,0,:],M[:,1,:]
            co,si=np.cos(h),np.sin(h)
            r[:],s[:]=co*r-si*s,si*r+co*s
    return v**2


def reference(n,edges,x):
    """Independent tensor evolution by real parity rotations, then tilted X eigenbras."""
    v=np.zeros([2]*n);v[(0,)*n]=1.
    for i,j,a in edges:
        A=np.moveaxis(v,(i,j),(0,1))
        for t in (0,1):
            r=A[0,t].copy();s=A[1,1-t].copy()
            A[0,t]=np.cos(a)*r-np.sin(a)*s
            A[1,1-t]=np.sin(a)*r+np.cos(a)*s
    # Eigenvectors of x Z + sqrt(1-x^2) X, one per row.
    u,w=np.sqrt((1+x)/2),np.sqrt((1-x)/2)
    U=np.array([[u,w],[w,-u]])
    for i in range(n):
        v=np.moveaxis(np.tensordot(U,v,axes=(1,i)),0,i)
    return v.T.ravel()**2


def check():
    rng=np.random.default_rng(720419)
    errs=[]
    for n in (1,2,3,4,6,8,10,12):
        for x in (-1.,-.44,0.,.38,.91,1.):
            edges=[(i,j,rng.uniform(-2.,2.)) for i,j in combinations(range(n),2)]
            rng.shuffle(edges)
            if n>=2:edges.append((0,1,.41))
            s=compile_qasm(n,edges,x)
            assert inventory(s)==counts(n,len(edges))
            errs.append(float(max(abs(replay(s)-reference(n,edges,x)))))
    # Random signs remove all computational coherences from a vacuum input.
    # A diagonal state is updated by independent pair flips of probability sin^2(a).
    control=[]
    for n in (2,3,4):
        edges=[(i,j,rng.uniform(-1.,1.)) for i,j in combinations(range(n),2)]
        edges.append((0,1,.31));rng.shuffle(edges)
        X=np.array([[(1-2*((y>>i)&1)) for i in range(n)] for y in range(1<<n)])
        for x in (0.,.37,-.8,1.):
            p=np.zeros(1<<n)
            for signs in product([-1,1],repeat=len(edges)):
                p+=replay(compile_qasm(n,[(i,j,a*s) for (i,j,a),s in zip(edges,signs)],x))/(1<<len(edges))
            for mask in range(1<<n):
                pred=x**mask.bit_count()*np.prod([np.cos(2*a) for i,j,a in edges if ((mask>>i)^(mask>>j))&1])
                obs=p@np.prod(X[:,[j for j in range(n) if (mask>>j)&1]],axis=1)
                control.append(abs(pred-obs))
    print(len(errs),'programs against direct parity evolution, max error',max(errs))
    print(len(control),'dephased moments from complete sign ensembles, max error',max(control))
    assert max(errs)<1.e-12 and max(control)<1.e-12


def witness(save=False):
    from amp_decode import from_counts
    eps=.1
    h=eps*np.sqrt(1-eps**2)
    R=np.zeros((4,2));R[0]=np.sqrt((1-eps**2)/2);R[3]=np.array([1,-1])*eps/np.sqrt(2.)
    if save:np.save('switness_basis.npy',R)
    np.testing.assert_allclose(R,np.load('switness_basis.npy'),atol=1.e-15)
    data={}
    for x,tag in ((0.,'balanced'),(.5,'tilted')):
        q0=np.array([.5+h*x*x,.5-h*x*x])
        d=2*h*(1-x*x)*np.array([1.,-1.])
        for counts_B,name in [((2,0),'plus'),((0,2),'minus')]:
            p=np.asarray(counts_B)/sum(counts_B)
            neggrad=2*np.sqrt(p/q0)@d
            a=float(np.sign(neggrad)*np.pi/8)
            stem='switness_'+tag+'_'+name
            file=Path(stem+'.qasm')
            if save:write(file,2,[(0,1,a)],x)
            assert file.read_text()==compile_qasm(2,[(0,1,a)],x)
            probs=replay(file.read_text());q=from_counts(R,enumerate(probs))
            assert max(abs(probs-reference(2,[(0,1,a)],x)))<1.e-13
            expected=q0+.5*np.sin(2*a)*d
            np.testing.assert_allclose(q,expected,atol=1.e-13,rtol=0)
            def I(v):return float(4*(1.-np.sqrt(p)@np.sqrt(v)))
            def decoded(t):return from_counts(R,enumerate(replay(compile_qasm(2,[(0,1,t)],x))))
            t=1.e-5
            numeric=(I(decoded(-t))-I(decoded(t)))/(2*t)
            assert abs(numeric-neggrad)<1.e-9
            assert I(q)<I(q0)<I(decoded(-a))
            np.testing.assert_allclose((q+decoded(-a))/2,q0,atol=1.e-13,rtol=0)
            data[stem]=dict(counts=list(counts_B),x=x,angle=a,negative_gradient=float(neggrad),
                            finite_difference=numeric,probabilities=probs.tolist(),masses=q.tolist(),
                            averaged_masses=q0.tolist(),I_before=I(q0),I_after=I(q),I_reversed=I(decoded(-a)))
            print(stem,'counts',counts_B,'negative derivative',neggrad,'angle',a,'masses',q,'I before / after',I(q0),I(q))
    if save:Path('switness.json').write_text(json.dumps(data,indent=2)+'\n')
    for k,z in json.loads(Path('switness.json').read_text()).items():
        for name,val in z.items():np.testing.assert_allclose(data[k][name],val,atol=1.e-9,rtol=0.)


if __name__=='__main__':
    check()
    witness('--save' in sys.argv)
