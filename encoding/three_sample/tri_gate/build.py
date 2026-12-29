"""Compile repeated charge-conserving butterfly exchanges in OpenQASM 2."""
import argparse,hashlib,json
from math import isfinite,pi,acos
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
    q=1<<t
    return [(i,i+q) for i in range(m-q) if not i&q]

def circuit(z,phase,g,d,sweeps=2,masks=None):
    """Each wire receives a Z mean z and a phase. One optional Z-mask per exchange layer."""
    z=list(map(float,z));phase=list(map(float,phase))
    m=len(z);sweeps=index(sweeps);g,d=map(float,(g,d))
    if not m or len(phase)!=m:raise ValueError('Supply one Z mean and one phase per mode')
    if sweeps<0:raise ValueError('Use a nonnegative sweep count')
    if not all(map(isfinite,z+phase+[g,d])) or any(abs(v)>1.+1.e-14 for v in z):raise ValueError('Finite angles and means in [-1,1] required')
    depth=(m-1).bit_length();L=sweeps*depth
    masks=[0]*L if masks is None else list(map(index,masks))
    if len(masks)!=L or any(v<0 or v>=1<<m for v in masks):raise ValueError('Use one m-bit mask per layer')
    lines=['OPENQASM 2.0;','include "qelib1.inc";',f'qreg q[{m}];',f'creg c[{m}];']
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
    for i,a in enumerate(z):rotation('y',i,acos(max(-1.,min(1.,a))))
    for i,a in enumerate(phase):
        if a:rotation('z',i,a)
    for layer,mask in enumerate(masks):
        for i in range(m):
            if mask>>i&1:lines.append(f'z q[{i}];')
        for i,j in matching(m,layer%depth):edge(i,j)
    lines.extend(f'measure q[{i}] -> c[{i}];' for i in range(m))
    return '\n'.join(lines)+'\n'

def cases():
    rng=Random(8521691)
    for m in [2,3,4,5,7,8]:
        z=[round(rng.uniform(-.32,.95),8) for _ in range(m)]
        phase=[round(rng.uniform(-1.2,1.3),8) for _ in range(m)]
        depth=(m-1).bit_length()
        for sweeps in (1,2,3):
            for tag in ['coh','full','boundary']:
                L=depth*sweeps
                if tag=='boundary' and sweeps==1:continue
                masks=[rng.randrange(1<<m) if tag=='full' or (i and not i%depth) else 0 for i in range(L)] if tag!='coh' else None
                yield f'm{m}_s{sweeps}_{tag}',dict(z=z,phase=phase,g=.35,d=.74,sweeps=sweeps,masks=masks)
    yield 'witness',dict(z=[.1,-.31,.51,.05,.71,.03,.77],phase=[-.44,.02,-.07,.13,.45,.09,.82],g=.39,d=.74,sweeps=3)
    yield 'single',dict(z=[.27],phase=[.91],g=.25,d=.74)
    yield 'empty',dict(z=[.6,-.19,.9],phase=[.77,.2,-.81],g=.47,d=.74,sweeps=0)
    yield 'basis',dict(z=[-1,1,1,1,-1],phase=[1.33,0.,.47,-1.,.59],g=.08,d=1e-7,sweeps=4)
    yield 'zz_only',dict(z=[.42,.04,.55,.37],phase=[.77,.91,.4,.3],g=0.,d=.55,sweeps=3)
    yield 'xy_only',dict(z=[.14,-.21,.86,.31],phase=[.17,.5,.6,.1],g=-.41,d=0.,sweeps=2)
    yield 'global',dict(z=[0.]*6,phase=[.44]*6,g=.71,d=.74,sweeps=3)
    yield 'all_zero',dict(z=[.37,.12,.22,.41,.59,.17],phase=[0.]*6,g=0.,d=0.,sweeps=3)
def save():
    rows=[]
    for name,cfg in cases():
        code=circuit(**cfg).encode('ascii');path=HERE/(name+'.qasm');path.write_bytes(code)
        rows.append(dict(file=path.name,cfg=cfg,sha256=hashlib.sha256(code).hexdigest()))
    (HERE/'manifest.json').write_text(json.dumps(rows,indent=1)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--z',nargs='+',type=float,default=[.16,.34,-.1])
    p.add_argument('--phase',nargs='+',type=float,default=[.4,.1,-.21])
    p.add_argument('--g',type=float,default=.35)
    p.add_argument('--d',type=float,default=.74)
    p.add_argument('--sweeps',type=int,default=2)
    p.add_argument('--masks',nargs='+',type=int)
    p.add_argument('--save',action='store_true')
    args=p.parse_args()
    if args.save:save()
    else:print(circuit(args.z,args.phase,args.g,args.d,args.sweeps,args.masks),end='')
