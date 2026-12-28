"""Compile an open chain with exchange, ZZ phase and a weak pair source."""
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
    return [(j,j+1) for j in range(t%2,m-1,2)]

def circuit(theta,g,d,e,L=2,masks=None):
    """Even sites are A. Odd sites are the charge B. All bits are read out."""
    theta=list(map(float,theta));n=len(theta);m=n//2;L=index(L)
    if not n or n%2 or L<0:raise ValueError('Use a positive even number of wires and nonnegative depth')
    masks=[0]*L if masks is None else list(map(index,masks))
    if len(masks)!=L or any(v<0 or v>=1<<m for v in masks):raise ValueError('One m-bit mask per layer required')
    g,d,e=map(float,(g,d,e))
    if not all(map(isfinite,[g,d,e])):raise ValueError('Finite couplings required')
    lines=['OPENQASM 2.0;','include "qelib1.inc";',f'qreg q[{n}];',f'creg c[{n}];']
    def rotation(op,i,a):lines.append(f'r{op}({number(a)}) q[{i}];')
    def cx(i,j):lines.append(f'cx q[{i}],q[{j}];')
    def zz(i,j,a):
        cx(i,j);rotation('z',j,a);cx(i,j)
    def edge(i,j):
        # A common pi/4 Z frame sends XX-YY to XY+YX.
        if e:
            for k in (i,j):rotation('z',k,-pi/4)
        if g+e:
            for k in (i,j):lines.append(f'h q[{k}];')
            zz(i,j,g+e)
            for k in (i,j):lines.append(f'h q[{k}];')
        if g-e:
            for k in (i,j):rotation('x',k,pi/2)
            zz(i,j,g-e)
            for k in (i,j):rotation('x',k,-pi/2)
        if e:
            for k in (i,j):rotation('z',k,pi/4)
        if d:zz(i,j,d)
    for i,a in enumerate(theta):
        if pi/2!=a:rotation('y',i,pi/2-a)
    for i in range(0,n,2):cx(i,i+1)
    for t,mask in enumerate(masks):
        for a in range(m):
            if mask>>a&1:lines.append(f'z q[{2*a+1}];')
        for i,j in matching(m,t):edge(2*i+1,2*j+1)
    lines.extend(f'measure q[{i}] -> c[{i}];' for i in range(n))
    return '\n'.join(lines)+'\n'

def cases():
    rng=Random(7252821)
    for m in [2,3,4,5]:
        theta=[round(rng.uniform(-1.44,1.44),8) for _ in range(2*m)]
        for L in [1,2,4]:
            for tag,g,d,e in [('coh',.61,.48,.046),('conserve',.74,-.36,0.),('masked',-.31,.78,-.081),('source',0.,.64,.07)]:
                masks=[rng.randrange(1<<m) for _ in range(L)] if tag=='masked' else None
                yield f'm{m}_L{L}_{tag}',dict(theta=theta,g=g,d=d,e=e,L=L,masks=masks)
    yield 'witness',dict(theta=[.91,-1.24,.78,.59,-.4,.85,1.18,-.71,-1.11,.39],g=.71,d=.83,e=.048,L=4)
    yield 'wide',dict(theta=[rng.uniform(-1.37,1.37) for _ in range(12)],g=.39,d=.51,e=-.032,L=3,masks=[2,18,7])
    yield 'single',dict(theta=[.34,.17],g=.25,d=.83,e=.06,L=4,masks=[0,1,0,1])
    yield 'empty',dict(theta=[.6,-.9,.28,-.76,.4,-.88],g=.79,d=.49,e=.09,L=0)
    yield 'basis',dict(theta=[pi/2,-pi/2,-pi/2,-pi/2,pi/2,pi/2],g=.08,d=1e-7,e=.08,L=3)
    yield 'cancel',dict(theta=[1.22,.4,.55,.37,.43,-.58,.98,.32],g=-.07,d=0.,e=.07,L=4)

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
    p.add_argument('--g',type=float,default=.71)
    p.add_argument('--d',type=float,default=.83)
    p.add_argument('--e',type=float,default=.048)
    p.add_argument('--L',type=int,default=2)
    p.add_argument('--masks',nargs='+',type=int)
    p.add_argument('--save',action='store_true')
    args=p.parse_args()
    if args.save:save()
    else:print(circuit(args.theta,args.g,args.d,args.e,args.L,args.masks),end='')
