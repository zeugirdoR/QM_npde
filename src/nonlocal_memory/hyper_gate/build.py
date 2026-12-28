"""Compile one weighted graph experiment to OpenQASM 2 using only the standard library."""
from math import isfinite
from pathlib import Path
from operator import index
from random import Random
import argparse, hashlib, json

HERE = Path(__file__).resolve().parent


def gate_angle(x):
    # A decimal point allows exponential notation in OpenQASM 2 real literals.
    x = float(x)
    if not isfinite(x):
        raise ValueError('Nonfinite gate angle')
    s = repr(x)
    if 'e' in s and '.' not in s:
        s = s.replace('e','.0e')
    return s


def graph(m,k,phi,eta):
    """Intragroup stars and all signed intergroup hub-to-leaf phases."""
    if index(m)<1 or index(k)<2:
        raise ValueError('Use one or more groups and at least two folds')
    return [(a*k,b*k+r,float(phi if a==b else eta*(-1)**(a+b+r+a*b)))
            for a in range(m) for b in range(m) for r in range(1,k)]


def signed_edges(edges,k,code):
    """Reverse all CP phases incident on leaves r if bit r-1 of code is set."""
    if not 0<=index(code)<(1<<(k-1)):
        raise ValueError('Invalid leaf sign pattern')
    return [(i,j,(-phase if (code>>(j%k-1))&1 else phase)) for i,j,phase in edges]


def circuit(theta,k,edges,mask=0):
    """Collect terminal bits in a little-endian integer. Bit zero is the first hub."""
    theta = [float(t) for t in theta]
    n,k,mask = len(theta),index(k),index(mask)
    if k<2 or not n or n%k or not 0<=mask<(1<<n):
        raise ValueError('Invalid fold count, register length or preprogrammed phase mask')
    lines=['OPENQASM 2.0;','include "qelib1.inc";',f'qreg q[{n}];',f'creg c[{n}];']
    for i,t in enumerate(theta):
        if t:
            lines.append(f'ry({gate_angle(t)}) q[{i}];')
    for i in range(n):
        if (mask>>i)&1:
            lines.append(f'z q[{i}];')
    for i,j,t in edges:
        i,j,t=index(i),index(j),float(t)
        if i==j or not (0<=i<n and 0<=j<n):
            raise ValueError('Each phase must join two distinct memory sites')
        if not t:
            continue
        p,q=gate_angle(t/2),gate_angle(-t/2)
        lines.extend([f'u1({p}) q[{i}];',f'cx q[{i}],q[{j}];',f'u1({q}) q[{j}];',
                      f'cx q[{i}],q[{j}];',f'u1({p}) q[{j}];'])
    for i in range(n):
        if i%k==0:
            lines.append(f'sdg q[{i}];')
        lines.append(f'h q[{i}];')
    lines.extend(f'measure q[{i}] -> c[{i}];' for i in range(n))
    return '\n'.join(lines)+'\n'


def examples():
    rng=Random(264307)
    for m,k in [(1,2),(2,2),(3,2),(2,3),(1,4),(2,4),(3,4),(2,5),(2,6)]:
        n=m*k
        angles=[round(rng.uniform(-1.4,1.4),8) for _ in range(n)]
        for tag,phi,eta,mask in [('coh',.85,.32,0),('mask',.85,.32,rng.randrange(1,1<<n)),
                                 ('stars',.85,0.,0),('cross',0.,-.32,0),('empty',0.,0.,0)]:
            yield f'm{m}_k{k}_{tag}',angles,k,graph(m,k,phi,eta),mask
    theta=[1.27,1.14,-1.36,.99,1.18,-1.05,.83,1.33,1.22,.87,1.08,-1.17]
    e=graph(3,4,.74,.41)
    for code in range(8):
        label='witness' if code==0 else f'witness_s{code}'
        yield label,theta,4,signed_edges(e,4,code),0
    yield 'asymmetric',[.3,0.,-.8,1.07,1.13,.45],3,[(4,2,.37),(5,0,1.e-8),(1,3,-.6),(4,2,.21)],37


def save():
    manifest=[]
    for name,theta,k,edges,mask in examples():
        f=name+'.qasm'
        code=circuit(theta,k,edges,mask).encode('ascii')
        (HERE/f).write_bytes(code)
        manifest.append(dict(file=f,theta=theta,k=k,edges=edges,mask=mask,sha256=hashlib.sha256(code).hexdigest()))
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=1)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--theta',nargs='+',type=float,default=[1.27,1.14,-1.36,.99,1.18,-1.05,.83,1.33])
    parser.add_argument('--k',type=int,default=4)
    parser.add_argument('--phi',type=float,default=.74)
    parser.add_argument('--eta',type=float,default=.41)
    parser.add_argument('--mask',type=int,default=0)
    parser.add_argument('--save',action='store_true')
    args=parser.parse_args()
    if args.save:
        save()
    else:
        print(circuit(args.theta,args.k,graph(len(args.theta)//args.k,args.k,args.phi,args.eta),args.mask),end='')
