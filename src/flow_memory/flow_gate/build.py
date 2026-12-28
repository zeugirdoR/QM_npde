"""Compile charge-conserving exchange on tree, cascade or butterfly networks."""
import argparse,hashlib,json
from math import isfinite,pi,sin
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

def matching(m,t,layout='tree'):
    q=1<<t
    if layout=='cascade' and t%2:
        return [(i,i+q) for i in range(0,m-q,q//2) if i&q==0]
    if layout in ('tree','cascade'):return [(i,i+q) for i in range(0,m-q,2*q)]
    if layout=='butterfly':return [(i,i+q) for i in range(m-q) if i&q==0]
    raise ValueError('Use tree, butterfly or cascade')

def circuit(theta,phase,g,d,layout='tree',L=None,masks=None):
    """Inputs [A0,B0,A1,B1,...], one phase per B and optionally one Z mask per layer."""
    theta=list(map(float,theta));phase=list(map(float,phase))
    n=len(theta);m=n//2
    if not n or n%2 or len(phase)!=m:raise ValueError('Supply two angles and one phase per pair')
    if layout not in ('tree','butterfly','cascade'):raise ValueError('Use tree, butterfly or cascade')
    L=(m-1).bit_length() if L is None else index(L)
    if L<0:raise ValueError('Depth must be nonnegative')
    masks=[0]*L if masks is None else list(map(index,masks))
    if len(masks)!=L or any(v<0 or v>=1<<m for v in masks):raise ValueError('Use one nonnegative m-bit mask per layer')
    g,d=map(float,(g,d))
    if not all(map(isfinite,theta+phase+[g,d])):raise ValueError('Finite angles required')
    lines=['OPENQASM 2.0;','include "qelib1.inc";',f'qreg q[{n}];',f'creg c[{n}];']
    def rotation(op,i,a):lines.append(f'r{op}({number(a)}) q[{i}];')
    def cx(i,j):lines.append(f'cx q[{i}],q[{j}];')
    def zz(i,j,a):
        cx(i,j);rotation('z',j,a);cx(i,j)
    def edge(i,j):
        if g:
            for k in (i,j):lines.append(f'h q[{k}];')
            zz(i,j,g)
            for k in (i,j):lines.append(f'h q[{k}];')
            for k in (i,j):rotation('x',k,pi/2)
            zz(i,j,g)
            for k in (i,j):rotation('x',k,-pi/2)
        if d:zz(i,j,d)
    for i,a in enumerate(theta):
        if pi/2!=a:rotation('y',i,pi/2-a)
    for i in range(0,n,2):cx(i,i+1)
    for i,a in enumerate(phase):
        if a:rotation('z',2*i+1,a)
    for t,mask in enumerate(masks):
        for a in range(m):
            if mask>>a&1:lines.append(f'z q[{2*a+1}];')
        for i,j in matching(m,t,layout):edge(2*i+1,2*j+1)
    lines.extend(f'measure q[{i}] -> c[{i}];' for i in range(n))
    return '\n'.join(lines)+'\n'

def cases():
    rng=Random(7253331)
    for m in [2,3,4,5,6]:
        theta=[round(rng.uniform(-1.44,1.44),8) for _ in range(2*m)]
        phase=[round(1.45*sin(t)**2,10) for t in theta[::2]]
        L=(m-1).bit_length()
        for layout in ['tree','butterfly','cascade']:
            for tag,g,d in [('coh',.61,.48),('reverse',.61,.48),('flat',.4,.65),('masked',-.31,.78),('first',.56,.22)]:
                p=phase if tag not in ('reverse','flat') else [-u if tag=='reverse' else 0. for u in phase]
                masks=[rng.randrange(1<<m) for _ in range(L)] if tag=='masked' else None
                yield f'm{m}_{layout}_{tag}',dict(theta=theta,phase=p,g=g,d=d,layout=layout,L=1 if tag=='first' else L,masks=masks)
    th=[.91,-1.24,.78,.59,-.4,.85,1.18,-.71,-1.11,.39]
    for layout in ['tree','butterfly','cascade']:
        yield 'witness_'+layout,dict(theta=th,phase=[1.78*sin(u)**2 for u in th[::2]],g=.71,d=.83,layout=layout)
    yield 'single',dict(theta=[.34,.17],phase=[1.02],g=.25,d=.83)
    yield 'empty',dict(theta=[.6,-.9,.28,-.76,.4,-.88],phase=[.77,.2,-.81],g=.79,d=.49,L=0)
    yield 'basis',dict(theta=[pi/2,-pi/2,-pi/2,-pi/2,pi/2,pi/2],phase=[1.33,0.,.47],g=.08,d=1e-7)
    yield 'zz_only',dict(theta=[1.22,.4,.55,.37,.43,-.58,.98,.32],phase=[.77,.91,.4,.3],g=0.,d=.07)
    yield 'xy_only',dict(theta=[.15,-.47,.37,.67,.21,.89,.66,.21],phase=[.17,.5,.6,.1],g=-.41,d=0.,layout='butterfly')
    yield 'wide',dict(theta=[round(rng.uniform(-1.37,1.37),8) for _ in range(14)],phase=[.1,.7,.31,1.1,-.3,.55,-.77],g=.39,d=.51,layout='butterfly',masks=[2,18,7])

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
    p.add_argument('--phase',nargs='+',type=float,default=[1.1,.9,.24])
    p.add_argument('--g',type=float,default=.71)
    p.add_argument('--d',type=float,default=.83)
    p.add_argument('--layout',choices=['tree','butterfly','cascade'],default='tree')
    p.add_argument('--L',type=int)
    p.add_argument('--masks',nargs='+',type=int)
    p.add_argument('--save',action='store_true')
    args=p.parse_args()
    if args.save:save()
    else:print(circuit(args.theta,args.phase,args.g,args.d,args.layout,args.L,args.masks),end='')
