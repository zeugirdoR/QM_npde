"""All-site X measurements for real even/odd Droplet rotations.

OpenQASM 2. Logical site i occupies qubit i and is returned as integer bit i.
The entire measurement is unconditional. Run this module to verify the compiler.
"""
from collections import Counter
from operator import index
from pathlib import Path
import itertools
import re
import numpy as np


def counts(N,E):
    """Unoptimized logical gate inventory. There are also N final measurements."""
    N,E=index(N),index(E)
    if N<1 or E<0:
        raise ValueError('Require N>=1 and E>=0')
    result=dict(width=N,ry=2*N+4*E,cx_equiv=2*E)
    if E:
        result['cx']=2*E
    return result


def inventory(text):
    lines=text.splitlines()
    N=int(re.fullmatch(r'qreg q\[(\d+)\];',lines[2]).group(1))
    c=Counter(row.split('(')[0].split()[0] for row in lines[4:-N])
    return dict(c,width=N,cx_equiv=c['cx'])


def randomized(edges,rng):
    """One preselected random sign per edge, shared by its two angles."""
    return [(i,j,s*a,s*b) for i,j,a,b in edges for s in [2*int(rng.integers(2))-1]]


def witness(s=1):
    """Use alpha=np.zeros(3). Only the joint X correlations reveal s."""
    if s not in (-1,1):
        raise ValueError('Choose s=+1 or s=-1')
    return [(1,2,s*np.pi/4,0.),(0,1,np.pi/4,np.pi/4)]


def compile_qasm(alpha,edges):
    """Emit a complete all-X program. alpha[i] is the site's initial half-angle."""
    alpha=np.asarray(alpha)
    if alpha.ndim!=1 or not len(alpha) or not np.isrealobj(alpha) or not np.isfinite(alpha).all():
        raise ValueError('Expected a nonempty vector of real initial half-angles')
    N=len(alpha)
    lines=['OPENQASM 2.0;', 'include "qelib1.inc";',f'qreg q[{N}];',f'creg c[{N}];']
    def ry(angle,site):
        lines.append(f'ry({angle:.17e}) q[{site}];')
    for i,u in enumerate(alpha):
        ry(2*float(u),i)
    for i,j,a,b in edges:
        i,j,a,b=index(i),index(j),float(a),float(b)
        if not (0<=i<N and 0<=j<N and i!=j and np.isfinite([a,b]).all()):
            raise ValueError('Invalid oriented pair')
        cx=f'cx q[{i}],q[{j}];'
        ry(-np.pi/2,i)
        lines.append(cx)
        ry(a+b,i)
        ry(a-b,j)
        lines.append(cx)
        ry(np.pi/2,i)
    for i in range(N):
        ry(-np.pi/2,i)
    lines.extend(f'measure q[{i}] -> c[{i}];' for i in range(N))
    return '\n'.join(lines)+'\n'


def write(path,alpha,edges):
    """Write a standalone program and return its logical gate counts."""
    program=compile_qasm(alpha,edges)
    Path(path).write_text(program)
    return inventory(program)


def replay(text):
    """Direct all-wire replay of the serialized Ry/CNOT gates, for small programs."""
    lines=text.splitlines()
    assert lines[:2]==['OPENQASM 2.0;', 'include "qelib1.inc";']
    N=int(re.fullmatch(r'qreg q\[(\d+)\];',lines[2]).group(1))
    if not 1<=N<=20:
        raise ValueError('Use 1..20 logical sites for this exact replay')
    assert lines[3]==f'creg c[{N}];'
    assert lines[-N:]==[f'measure q[{i}] -> c[{i}];' for i in range(N)]
    v=np.zeros(1<<N);v[0]=1.
    ids=np.arange(1<<N)
    for row in lines[4:-N]:
        if row.startswith('cx '):
            i,j=map(int,re.fullmatch(r'cx q\[(\d+)\],q\[(\d+)\];',row).groups())
            assert i!=j and max(i,j)<N
            v=v[ids^(((ids>>i)&1)<<j)]
        else:
            a,i=re.fullmatch(r'ry\(([^)]+)\) q\[(\d+)\];',row).groups()
            i=int(i);a=.5*float(a);assert i<N and np.isfinite(a)
            z=v.reshape(-1,2,1<<i)
            x,y=z[:,0],z[:,1]
            c,s=np.cos(a),np.sin(a)
            x[:],y[:]=c*x-s*y,s*x+c*y
    return v*v


def moments(p):
    """Full joint X-law to its first and second sign moments. Small N only."""
    N=len(p).bit_length()-1
    assert len(p)==1<<N
    S=1.-2.*((np.arange(len(p))[:,None]>>np.arange(N))&1)
    return p@S,S.T@(p[:,None]*S)


def _reference(alpha,edges):
    """Dense tensor reference in site order, direct parity blocks then Hadamards."""
    v=np.array(1.)
    for u in alpha:
        v=np.multiply.outer(v,[np.cos(u),np.sin(u)])
    for i,j,a,b in edges:
        z=np.moveaxis(v,(i,j),(0,1))
        for k,u in enumerate((a,b)):
            x=z[0,k].copy();y=z[1,1-k].copy()
            z[0,k]=np.cos(u)*x-np.sin(u)*y
            z[1,1-k]=np.sin(u)*x+np.cos(u)*y
    for i in range(len(alpha)):
        z=np.moveaxis(v,i,0)
        x,y=z[0].copy(),z[1].copy()
        z[0]=(x+y)/np.sqrt(2.);z[1]=(x-y)/np.sqrt(2.)
    return v.T.ravel()**2


def _sign_average(alpha,edges):
    """Independent density-matrix propagation for tiny signed ensembles."""
    N=len(alpha)
    v=np.array([1.])
    for u in alpha:
        v=np.kron([np.cos(u),np.sin(u)],v)
    R=np.outer(v,v)
    ids=np.arange(len(v))
    for i,j,a,b in edges:
        i1=(ids>>i)&1;j1=(ids>>j)&1
        h=np.where(i1==j1,a,b)
        permutation=ids^(1<<i)^(1<<j)
        C=np.diag(np.cos(h));S=np.zeros_like(C)
        S[permutation,ids]=(1-2*i1)*np.sin(h)
        R=C@R@C.T+S@R@S.T
    H=np.ones((1,1))
    for _ in range(N):
        H=np.kron(H,np.array([[1.,1.],[1.,-1.]])/np.sqrt(2.))
    return np.diag(H@R@H.T)


def dephased_x(alpha,edges):
    """Exact single-site means after independent edge sign randomization."""
    x=np.sin(2*np.asarray(alpha,dtype=float))
    for i,j,a,b in edges:
        x[i]*=np.cos(a+b);x[j]*=np.cos(a-b)
    return x


def _check_ordered_product():
    # Verify the full product law, and test sufficiency of gate order as a control.
    rng=np.random.default_rng(22);ordered=[];shuffled=[]
    for N in range(3,9):
        alpha=rng.normal(size=N)
        pairs=list(itertools.combinations(range(1,N),2))+[(0,j) for j in range(1,N)]
        E=[(i,j,*rng.normal(size=2)) for i,j in pairs]
        x=dephased_x(alpha,E)
        signs=1.-2.*((np.arange(1<<N)[:,None]>>np.arange(N))&1)
        target=np.prod((1+signs*x)/2,axis=1)
        p=_sign_average(alpha,E)
        ordered.append(float(max(abs(target-p))))
        rng.shuffle(E)
        p=_sign_average(alpha,E)
        shuffled.append(float(max(abs(target-p))))
        mx,mxx=moments(p);XX=np.outer(x,x);np.fill_diagonal(XX,1.)
        assert max(abs(mx-x))<1.e-12 and np.max(abs(mxx-XX))<1.e-12
    assert max(ordered)<1.e-12 and max(shuffled)>1.e-6
    print('Complete ordered sign-average product-law checks',len(ordered),'max error',max(ordered))
    print('Shuffled schedules, max joint difference from product of means',max(shuffled))


def check():
    rng=np.random.default_rng(494961)
    errors=[];ensemble=[];moment_errors=[];sign_count=0
    for N in (1,2,3,4,5,6,8,10,13):
        for rep in range(5):
            alpha=rng.uniform(-1.,1.,N)
            if not rep:alpha[:]=0.
            edges=[(i,j,*rng.uniform(-2.,2.,2)) for i,j in itertools.combinations(range(N),2)]
            rng.shuffle(edges)
            if N>1:edges.extend([(1,0,-.7,.2),(0,1,.5,.1)])
            text=compile_qasm(alpha,edges)
            assert inventory(text)==counts(N,len(edges))
            errors.append(float(max(abs(replay(text)-_reference(alpha,edges)))))
    for N in (2,3,4,5):
        for repeated in (False,True):
            alpha=rng.normal(size=N)
            pairs=list(itertools.combinations(range(N),2));rng.shuffle(pairs)
            edges=[(i,j,*rng.uniform(-1.,1.,2)) for i,j in pairs[:5]]
            if repeated:edges.append((edges[0][1],edges[0][0],.3,-.7))
            ps=[]
            for signs in itertools.product((-1,1),repeat=len(edges)):
                signed=[(i,j,s*a,s*b) for s,(i,j,a,b) in zip(signs,edges,strict=True)]
                ps.append(replay(compile_qasm(alpha,signed)))
            sign_count+=len(ps)
            p=np.mean(ps,axis=0)
            ensemble.append(float(max(abs(p-_sign_average(alpha,edges)))))
            if not repeated:
                x=np.sin(2*alpha)
                for i,j,a,b in edges:
                    x[i]*=np.cos(a+b);x[j]*=np.cos(a-b)
                XX=np.outer(x,x);np.fill_diagonal(XX,1.)
                mx,mxx=moments(p)
                moment_errors.append(float(max(np.max(abs(x-mx)),np.max(abs(XX-mxx)))))
    assert max(errors+ensemble+moment_errors)<1e-11
    print('Serialized coherent circuits and inventory checks',len(errors),'max joint probability error',max(errors))
    print('Sign-averaged ensembles',len(ensemble),'compiled sign instances',sign_count,'max joint probability error',max(ensemble))
    print('Moment-factorization checks for one pass per edge',len(moment_errors),'max error',max(moment_errors))
    _check_ordered_product()
    for s in (1,-1):
        p=replay(compile_qasm(np.zeros(3),witness(s)))
        x,XX=moments(p)
        assert max(abs(x))<1.e-12
        assert np.max(abs(XX[np.triu_indices(3,1)]-[1,s,s]))<1.e-12
        print('Witness sign',s,'nonzero integer outcomes',np.flatnonzero(p>1.e-12).tolist(),
              'singles',np.round(x,10).tolist(),'XX01,XX02,XX12',np.round(XX[np.triu_indices(3,1)],10).tolist())
    assert max(abs(_sign_average(np.zeros(3),witness())-1/8))<1.e-12
    print('Witness after averaging over signs has uniform probability 1/8.')


if __name__=='__main__':check()
