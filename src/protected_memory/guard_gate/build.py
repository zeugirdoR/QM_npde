"""Compile a protected-readout Droplet packet into OpenQASM 2."""
import argparse,hashlib,json
from math import isfinite,pi
from operator import index
from pathlib import Path
from random import Random
HERE=Path(__file__).resolve().parent


def number(v):
    x=float(v)
    if not isfinite(x):raise ValueError('Finite angles required')
    s=repr(x)
    if 'e' in s and '.' not in s:s=s.replace('e','.0e')
    return s


def matching(m,t):
    """Return mode pairs, with one unpaired mode c."""
    c=(pow(2,t,m)-1)%m
    return [((c+u)%m,(c-u)%m) for u in range(1,m//2+1)]


def circuit(theta,beta,gamma,L,masks=None):
    """Site 2a reports the XX bit and 2a+1 reports the conserved parity bit."""
    theta=list(map(float,theta))
    n=len(theta);m=n//2;L=index(L)
    if not n or n%2 or m%2!=1 or L<0:raise ValueError('Use an odd number of two-qubit modes and nonnegative rounds')
    masks=[0]*L if masks is None else list(map(index,masks))
    if len(masks)!=L or any(v<0 or v>=1<<m for v in masks):raise ValueError('One m-bit mask per round required')
    beta,gamma=float(beta),float(gamma)
    b,g=number(beta),number(gamma)
    source=['OPENQASM 2.0;','include "qelib1.inc";',f'qreg q[{n}];',f'creg c[{n}];']
    def had(i):source.append(f'h q[{i}];')
    def cx(i,j):source.append(f'cx q[{i}],q[{j}];')
    def zz(i,j,a):
        cx(i,j);source.append(f'rz({a}) q[{j}];');cx(i,j)
    for i,v in enumerate(theta):
        a=pi/2-v
        if a:source.append(f'ry({number(a)}) q[{i}];')
    for t,mask in enumerate(masks):
        if beta:
            for i in range(0,n,2):
                had(i);had(i+1);zz(i,i+1,b);had(i);had(i+1)
        if gamma:
            for a,d in matching(m,t):zz(2*a,2*d,g)
        for a in range(m):
            if mask>>a&1:source.append(f'z q[{2*a}];')
    for i in range(0,n,2):
        cx(i,i+1);had(i)
    source.extend(f'measure q[{i}] -> c[{i}];' for i in range(n))
    return '\n'.join(source)+'\n'


def cases():
    rng=Random(245311)
    for m in [1,3,5]:
        theta=[round(rng.uniform(-1.45,1.45),9) for _ in range(2*m)]
        for L in [0,1,2,4,7]:
            for tag,b,g in [('coh',.73,-.62),('masked',-.33,.48),('xx',.73,0.),('zz',0.,-.62)]:
                if not L and tag!='coh':continue
                masks=[rng.randrange(1<<m) for _ in range(L)] if tag=='masked' else None
                yield f'm{m}_L{L}_{tag}',dict(theta=theta,beta=b,gamma=g,L=L,masks=masks)
    yield 'witness',dict(theta=[.91,-1.24,.78,.59,-.4,.85,1.18,-.71,-1.11,.39],beta=1.04,gamma=.92,L=4)
    yield 'zero',dict(theta=[0.]*6,beta=.3,gamma=.8,L=3)
    yield 'basis',dict(theta=[pi/2,-pi/2,-pi/2,-pi/2,pi/2,pi/2],beta=-.241,gamma=1.e-7,L=3)
    yield 'wide',dict(theta=[rng.uniform(-1.41,1.41) for _ in range(14)],beta=.55,gamma=-.46,L=3,masks=[0,21,17])


def save():
    rows=[]
    for name,cfg in cases():
        code=circuit(**cfg).encode('ascii')
        path=HERE/(name+'.qasm');path.write_bytes(code)
        rows.append(dict(file=path.name,cfg=cfg,sha256=hashlib.sha256(code).hexdigest()))
    (HERE/'manifest.json').write_text(json.dumps(rows,indent=1)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--theta',nargs='+',type=float,default=[.91,-1.24,.78,.59,-.4,.85])
    p.add_argument('--beta',type=float,default=1.04)
    p.add_argument('--gamma',type=float,default=.92)
    p.add_argument('--L',type=int,default=4)
    p.add_argument('--masks',nargs='+',type=int)
    p.add_argument('--save',action='store_true')
    args=p.parse_args()
    if args.save:save()
    else:print(circuit(args.theta,args.beta,args.gamma,args.L,args.masks),end='')
