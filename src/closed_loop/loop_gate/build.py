"""Closed-loop marginal-preserving switch networks, compiled into OpenQASM 2."""
import argparse
import hashlib
import json
import math
import operator
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent


def _rows(rows,b,d):
    vals=list(map(operator.index,rows))
    if len(vals)<2 or len(vals)%2 or b<1 or d<2:
        raise ValueError('Use an even number of rows, b positive and d at least two')
    if any(not 0<=v<(1<<(b*d)) for v in vals):
        raise ValueError('Row label outside the selected grid')
    return vals


def _mask(n,x):
    x=operator.index(x)
    if not 0<=x<(1<<n):raise ValueError('Mask outside the register')
    return x


def _sites(g,d):
    h=g//2
    for k in range(d):
        for i in range(h):
            yield k*h+i,k,i,h+(i+k)%h


def decode(rows,b,d,mask):
    """Apply all switch decisions to the initial data, including all repeated labels."""
    out=_rows(rows,b,d)
    s=_mask(len(out)//2*d,mask)
    for j,k,i,v in _sites(len(out),d):
        if s>>j&1:
            delta=(out[i]^out[v])&(((1<<b)-1)<<(k*b))
            out[i]^=delta
            out[v]^=delta
    return out


def draw_masks(h,d,L,mode,rng):
    """Generate the entire dephasing schedule in advance, with 2L-1 slots."""
    if h<1 or d<2 or L<1 or mode not in ('coherent','mid','cut','deph'):
        raise ValueError('Invalid circuit dimensions or dephasing control')
    n=h*d
    def draw():
        if hasattr(rng,'getrandbits'):return rng.getrandbits(n)
        return int.from_bytes(rng.bytes((n+7)//8),'little')&((1<<n)-1)
    return [draw() if mode=='deph' or mode==('cut' if j%2 else 'mid') else 0
            for j in range(2*L-1)]


def circuit(rows,b,d,a=.55,u=1.,phi=math.pi/2,L=1,masks=None,physical_rows=False):
    """Use h*d switches, optionally followed by a reversible full data decoder."""
    rows=_rows(rows,b,d)
    if L<1 or not all(math.isfinite(v) for v in (a,u,phi)) or u<0:
        raise ValueError('Expected finite angles, nonnegative decay and positive rounds')
    n=len(rows)//2*d
    m=b*d
    width=n+(len(rows)*m if physical_rows else 0)
    masks=[0]*(2*L-1) if masks is None else [_mask(n,x) for x in masks]
    if len(masks)!=2*L-1:raise ValueError('Use 2L-1 masks')
    lines=['OPENQASM 2.0;', 'include "qelib1.inc";',f'qreg q[{width}];',f'creg c[{width}];']
    def gate(op,*ix):lines.append(op+' '+','.join(f'q[{q}]' for q in ix)+';')
    def single(op,x,j):gate(f'{op}({x:.17g})',j)
    def zmask(v):
        for j in range(n):
            if v>>j&1:gate('z',j)
    def cp(i,j):
        if phi==math.pi:gate('cz',i,j)
        elif phi:
            single('u1',phi/2,i)
            single('u1',phi/2,j)
            gate('cx',i,j)
            single('u1',-phi/2,j)
            gate('cx',i,j)
    def fredkin(c,v,w):
        # CX(v,w) CCX(c,w,v) CX(v,w). Expand CCX into 6 CX, 2 H and 7 phases.
        gate('cx',v,w)
        gate('h',v)
        for j,sign in ((w,-1),(c,1),(w,-1)):
            gate('cx',j,v)
            single('u1',sign*math.pi/4,v)
        gate('cx',c,v)
        single('u1',math.pi/4,w)
        single('u1',math.pi/4,v)
        gate('h',v)
        gate('cx',c,w)
        single('u1',math.pi/4,c)
        single('u1',-math.pi/4,w)
        gate('cx',c,w)
        gate('cx',v,w)
    if physical_rows:
        for r,v in enumerate(rows):
            for j in range(m):
                if v>>j&1:gate('x',n+m*r+j)
    # A literal is a pair (switch, required bit) for a row to receive the larger value.
    z=[[None]*d for _ in rows]
    turns=[]
    B=(1<<b)-1
    for j,k,i,v in _sites(len(rows),d):
        x=(rows[i]>>(k*b))&B
        y=(rows[v]>>(k*b))&B
        if x==y:continue
        turns.append((j,a*math.exp(-u*((x-y)/B)**2)))
        z[i][k]=j,int(x<y)
        z[v][k]=j,int(y<x)
    links=[(k,k+1) for k in range(d-1)]+([(d-1,0)] if d>=3 else [])
    for ell in range(L):
        sign=1 if ell%2==0 else -1
        for j,t in turns:single('ry',2*sign*t,j)
        zmask(masks[2*ell])
        if phi:
            for row in z:
                for k,l in links:
                    if row[k] is None or row[l] is None:continue
                    i,p=row[k]
                    j,q=row[l]
                    if not p:gate('x',i)
                    if not q:gate('x',j)
                    cp(i,j)
                    if not q:gate('x',j)
                    if not p:gate('x',i)
        for j,t in turns:single('ry',-2*sign*t,j)
        if ell+1<L:zmask(masks[2*ell+1])
    if physical_rows:
        for j,k,i,v in _sites(len(rows),d):
            if z[i][k] is not None:
                for bit in range(k*b,(k+1)*b):fredkin(j,n+i*m+bit,n+v*m+bit)
    for j in range(width):lines.append(f'measure q[{j}] -> c[{j}];')
    return '\n'.join(lines)+'\n'


def fixtures():
    cases=[(1,2,[1,2]),(2,2,[1,10,13,7]),(3,3,[109,79,255,372]),
           (1,4,[5,9,2,12,10,6]),(2,3,[13,26,43,52,29,37]),
           (1,3,[1,3,5,6,4,2,0,7]),(2,6,[849,1141,238,3140])]
    gen=random.Random(29135981)
    for k,(b,d,x) in enumerate(cases):
        for L in (1,2,3):
            for mode in ('coherent','mid','cut','deph'):
                if L==1 and mode=='cut':continue
                yield f'g{len(x)}_b{b}_d{d}_L{L}_{mode}',dict(rows=x,b=b,d=d,a=.63,u=.4,
                    phi=[math.pi/2,math.pi,-.71][(k+L)%3],L=L,
                    masks=draw_masks(len(x)//2,d,L,mode,gen))
    for i,(b,d,x) in enumerate([(1,2,[1,2]),(2,2,[3,12]),(1,2,[0,1,2,3]),(1,3,[2,5])]):
        for mode in ['coherent','deph']:
            yield f'decoder_{i}_{mode}',dict(rows=x,b=b,d=d,a=.71,u=.7,phi=-1.17,L=2,
                     masks=draw_masks(len(x)//2,d,2,mode,gen),physical_rows=True)
    for tag,kw in [('zero_phase',dict(phi=0.)),('zero_angle',dict(a=0.)),
                   ('ties',dict(rows=[2,2,2,2])),('three_rounds',dict(L=3))]:
        yield tag,dict(dict(rows=[13,11,9,8],b=1,d=4,a=.58,u=1.,phi=.87,L=2),**kw)


def build():
    items=[]
    for name,opt in fixtures():
        code=circuit(**opt).encode('ascii')
        file=name+'.qasm'
        (HERE/file).write_bytes(code)
        items.append(dict(file=file,sha256=hashlib.sha256(code).hexdigest(),**opt))
    (HERE/'manifest.json').write_text(json.dumps(items,indent=1)+'\n')
    print('Wrote',len(items),'programs.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--save',action='store_true')
    p.add_argument('--rows',type=int,nargs='+')
    for arg,t,v in [('b',int,1),('d',int,3),('a',float,.55),('u',float,1.),('phi',float,math.pi/2),('L',int,1),('seed',int,497)]:
        p.add_argument('--'+arg,type=t,default=v)
    p.add_argument('--mode',default='coherent',choices=['coherent','mid','cut','deph'])
    p.add_argument('--physical-rows',action='store_true')
    opt=p.parse_args()
    if opt.save:build()
    elif opt.rows:
        masks=draw_masks(len(opt.rows)//2,opt.d,opt.L,opt.mode,random.Random(opt.seed))
        print(circuit(opt.rows,opt.b,opt.d,opt.a,opt.u,opt.phi,opt.L,masks,opt.physical_rows),end='')
    else:p.error('Use --rows followed by labels, or --save')
