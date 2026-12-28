"""Compile two independent angle streams and a shared persistent memory to OpenQASM 2.

No feedback, mid-circuit measurement, or discarded readout. Standard library only.
"""
from pathlib import Path
from math import isfinite, pi
from operator import index
import json, random, argparse, hashlib

HERE=Path(__file__).resolve().parent


def draw_masks(w,L,mode,rng):
    """One integer per available layer gap. Randomize each selected bit independently."""
    w,L=index(w),index(L)
    if w<1 or L<1 or mode not in ('coh','bridge','cut','deph'):
        raise ValueError('Use positive sizes and coh, bridge, cut or deph')
    def draw():
        if hasattr(rng,'getrandbits'): return rng.getrandbits(w)
        return int.from_bytes(rng.bytes((w+7)//8),'little') & ((1<<w)-1)
    return [draw() if mode=='deph' or (mode=='bridge' and j%4==1)
           or (mode=='cut' and j%4==3) else 0 for j in range(4*L-1)]


def circuit(x,y,gamma,L,s,masks=None,ports=True):
    """Compile a coherent arm, optionally with a predetermined Pauli Z mask schedule."""
    x,y=list(map(float,x)),list(map(float,y))
    w=len(x);gamma=float(gamma);L=index(L)
    if not w or len(y)!=w or L<1 or s not in (-1,1) or not all(map(isfinite,[*x,*y,gamma])):
        raise ValueError('Check angles, arm and round count')
    masks=[0]*(4*L-1) if masks is None else list(map(index,masks))
    if len(masks)!=4*L-1 or any(m<0 or m>=1<<w for m in masks):
        raise ValueError('Expected 4L-1 masks on w memory qubits')
    n=w+(2 if ports else 0)
    lines=['OPENQASM 2.0;', 'include "qelib1.inc";', f'qreg q[{n}];', f'creg c[{n}];']
    def gate(op,*sites):
        lines.append(op+' '+','.join(f'q[{j}]' for j in sites)+';')
    def turn(op,t,j):gate(f'{op}({t:.17g})',j)
    def write(stream,angle,port):
        for i,val in enumerate(stream):
            t=val*angle
            if not t:continue
            if not ports:turn('ry',t,i);continue
            # W = S H takes Z to Y. Compute the Y-basis bit into its population port.
            gate('sdg',i);gate('h',i)
            gate('cx',i,port);turn('rz',t,port);gate('cx',i,port)
            gate('h',i);gate('s',i)
    def pair(i,j,t):
        if not t:return
        # Real 01/10 rotation. The first named site is the first bit of the ket.
        gate('cx',i,j);turn('ry',t,i)
        gate('cx',j,i);turn('ry',-t,i);gate('cx',j,i);gate('cx',i,j)
        # Phase exp(i*t) only on |11>.
        turn('u1',t/2,i);turn('u1',t/2,j)
        gate('cx',i,j);turn('u1',-t/2,j);gate('cx',i,j)
    def mask(slot):
        if slot==len(masks):return
        for j in range(w):
            if masks[slot]>>j&1:gate('z',j)
    edges=[(i,i+1) for p in (0,1) for i in range(p,w-1,2)]
    for r in range(L):
        write(x,1/L,w)
        mask(4*r)
        for i,j in edges:pair(i,j,gamma)
        mask(4*r+1)
        write(y,s/L,w+1)
        mask(4*r+2)
        for i,j in reversed(edges):pair(i,j,-gamma)
        mask(4*r+3)
    lines.extend(f'measure q[{i}] -> c[{i}];' for i in range(n))
    return '\n'.join(lines)+'\n'


def fixtures():
    rng=random.Random(3578419)
    for w,L in [(1,1),(2,1),(2,3),(3,2),(4,3),(5,5),(6,2),(8,3)]:
        x=[rng.uniform(-1.45,1.45) for j in range(w)]
        y=[rng.uniform(-1.45,1.45) for j in range(w)]
        gamma=rng.uniform(.25,1.20)
        for s in (-1,1):
            for mode in ('coh','bridge','cut','deph'):
                yield f'w{w}_L{L}_{"plus" if s==1 else "minus"}_{mode}',dict(
                    x=x,y=y,gamma=gamma,L=L,s=s,ports=True,masks=draw_masks(w,L,mode,rng))
            yield f'w{w}_L{L}_{"plus" if s==1 else "minus"}_compact',dict(
                    x=x,y=y,gamma=gamma,L=L,s=s,ports=False)
    yield 'no_mixing',dict(x=[.31,-.1,.52,.9],y=[.81,.25,-.15,.72],gamma=0.,L=4,s=-1)
    yield 'cancel',dict(x=[.61,.4,-.72],y=[.61,.4,-.72],gamma=0.,L=3,s=-1)
    yield 'no_B',dict(x=[.5,.1,.8,.2],y=[0.]*4,gamma=.69,L=4,s=1)
    yield 'no_A',dict(x=[0.]*4,y=[1.,.4,-.75,-.2],gamma=-.81,L=2,s=-1)
    yield 'witness',witness()


def witness():
    return dict(x=[1.17,-.88,.61,.93],y=[.95,.73,-1.18,.58],gamma=.81,L=3,s=1)


def build():
    records=[]
    for tag,cfg in fixtures():
        p=HERE/(tag+'.qasm')
        code=circuit(**cfg).encode('ascii')
        p.write_bytes(code)
        records.append(dict(file=p.name,sha256=hashlib.sha256(code).hexdigest(),**cfg))
    (HERE/'manifest.json').write_text(json.dumps(records,indent=1)+'\n')
    print('Compiled',len(records),'programs')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save',action='store_true')
    parser.add_argument('--x',nargs='+',type=float,default=witness()['x'])
    parser.add_argument('--y',nargs='+',type=float,default=witness()['y'])
    parser.add_argument('--gamma',type=float,default=.81)
    parser.add_argument('--L',type=int,default=3)
    parser.add_argument('--arm',type=int,choices=[-1,1],default=1)
    parser.add_argument('--mode',choices=['coh','bridge','cut','deph'],default='coh')
    parser.add_argument('--seed',type=int,default=1844)
    parser.add_argument('--compact',action='store_true')
    args=parser.parse_args()
    if args.save:build()
    else:
        m=draw_masks(len(args.x),args.L,args.mode,random.Random(args.seed))
        print(circuit(args.x,args.y,args.gamma,args.L,args.arm,m,not args.compact),end='')
