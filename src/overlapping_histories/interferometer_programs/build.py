"""Dual-rail OpenQASM 2 compiler, using only the Python standard library."""
import argparse, hashlib, json, math
from pathlib import Path
HERE=Path(__file__).resolve().parent


def exchange(j,t):
    """One logical [[cos(t),-sin(t)],[sin(t),cos(t)]] rotation."""
    i=2*j
    return [f'cx q[{i+1}],q[{i}];',f'ry({t:.17g}) q[{i+1}];',
            f'cx q[{i}],q[{i+1}];',f'ry({-t:.17g}) q[{i+1}];',
            f'cx q[{i}],q[{i+1}];',f'cx q[{i+1}],q[{i}];']


def schedule(m,bits,L,a,collide=True):
    """Return V in chronological order as logical gate tuples."""
    ops=[]
    for ell in range(L):
        for j in range(m):
            v=a*(2.0**(-(j%bits)))*(1+.25*math.cos((ell+1)*(j+1)))
            ops.append(('pair',j,v if (ell+j)%2==0 else -v))
        if collide and ell<L-1:
            ops.extend(('cz',j,j+1) for j in range(ell%2,m-1,2))
    return ops


def circuit(x,m,bits=1,L=None,a=.55,tau=1.1,collide=True,mask=0):
    """One shot for the row address x, optionally with a midpoint Z mask."""
    if L is None:L=m
    if not all(isinstance(t,int) for t in (x,m,bits,L,mask)) or min(bits,m,L)<1 or m%bits:
        raise ValueError('Use integer input and mask, m a positive multiple of bits, and positive L')
    if not 0<=x<1<<m or not 0<=mask<1<<m or not all(map(math.isfinite,(a,tau))):
        raise ValueError('Input and mask must fit the register and angles must be finite')
    gates=schedule(m,bits,L,a,collide)
    out=['OPENQASM 2.0;', 'include "qelib1.inc";', f'qreg q[{2*m}];', f'creg c[{m}];']
    out.extend(f'x q[{2*j+((x>>j)&1)}];' for j in range(m))
    def push(op,reverse=False):
        typ,j,b=op
        if typ=='pair':out.extend(exchange(j,-b if reverse else b))
        else:out.append(f'cz q[{2*j+1}],q[{2*b+1}];')
    for op in gates:push(op)
    for j in range(m):
        out.append(f'u1({-tau:.17g}) q[{2*j+1}];')
        if (mask>>j)&1:out.append(f'z q[{2*j+1}];')
    for op in reversed(gates):push(op,True)
    out.extend(f'measure q[{2*j+1}] -> c[{j}];' for j in range(m))
    return '\n'.join(out)+'\n'


def row_label(row,bits):
    """Encode each [0,1) observation with low-index coordinates least significant."""
    if bits<1 or not row or any(not 0<=v<1 for v in row):raise ValueError('Need a unit-cube row and positive bit count')
    return sum(int(v*(1<<bits))<<(bits*j) for j,v in enumerate(row))


def examples():
    # Sixteen sectors at m=4, plus the full random-phase ensemble for x=0.
    for x in range(16):
        yield 4,1,x,True,1.1,0
        yield 4,1,x,False,1.1,0
    for mask in range(1,16):yield 4,1,0,True,1.1,mask
    for x in (0,5,15):yield 4,1,x,True,0.,0
    for x in (0,21,42,63):yield 6,2,x,True,1.1,0
    yield 6,2,21,False,1.1,0
    yield 6,2,21,True,0.,0


def build():
    items=[]
    for m,bits,x,collide,tau,mask in examples():
        kind='off' if tau==0 else ('coupled' if collide else 'free')
        name=f'm{m}_x{x:02d}_{kind}'+(f'_z{mask:02d}' if mask else '')+'.qasm'
        cfg=dict(x=x,m=m,bits=bits,L=m,a=.55,tau=tau,collide=collide,mask=mask)
        data=circuit(**cfg).encode('ascii')
        (HERE/name).write_bytes(data)
        items.append(dict(file=name,sha256=hashlib.sha256(data).hexdigest(),**cfg))
    (HERE/'manifest.json').write_text(json.dumps(items,indent=2)+'\n')
    print('Compiled',len(items),'programs.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--save',action='store_true',help='Rebuild the fixed programs and manifest')
    p.add_argument('--m',type=int,default=4,help='Address bits, required to match --row when specified')
    p.add_argument('--bits',type=int,default=1,help='Bits per coordinate')
    u=p.add_mutually_exclusive_group()
    u.add_argument('--x',type=int,help='Integer input address')
    u.add_argument('--row',type=float,nargs='+',help='Observation as unit-cube coordinates')
    p.add_argument('--layers',type=int,default=None)
    p.add_argument('--a',type=float,default=.55)
    p.add_argument('--tau',type=float,default=1.1)
    p.add_argument('--mask',type=int,default=0)
    p.add_argument('--free',action='store_true',help='Remove logical CZ collisions')
    args=p.parse_args()
    if args.save:build()
    else:
        if args.row is not None and len(args.row)*args.bits!=args.m:p.error('Require m = number of coordinates times bits')
        x=(args.x or 0) if args.row is None else row_label(args.row,args.bits)
        print(circuit(x,args.m,args.bits,args.layers,args.a,args.tau,not args.free,args.mask),end='')
