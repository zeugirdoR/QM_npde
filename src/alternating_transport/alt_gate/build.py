"""Alternating row and coordinate exchanges with nonlinear phases in OpenQASM 2."""
import argparse, hashlib, json, math, random
from pathlib import Path

HERE = Path(__file__).resolve().parent


def row_label(row, bits):
    """Quantize a point in the half-open unit cube, first coordinate least significant."""
    if type(bits) is not int or bits < 1 or not len(row) or not all(0 <= v < 1 for v in row):
        raise ValueError('Use finite coordinates in [0,1) and a positive number of bits')
    return sum(int(v*(1 << bits)) << (j*bits) for j, v in enumerate(row))


def exchange(i,j,t):
    """In the ordered basis 01,10, rotate by rows (cos,-sin) and (sin,cos)."""
    return [f'cx q[{i}],q[{j}];', f'ry({t:.17g}) q[{i}];',
            f'cx q[{j}],q[{i}];', f'ry({-t:.17g}) q[{i}];',
            f'cx q[{j}],q[{i}];', f'cx q[{i}],q[{j}];']


def layout(g,m):
    """Mask slots after logical layers, with both turn half-angles left explicit."""
    n=2*(g-1)
    return ['V']*n+(['phase','horizontal']+['V']*n)*(m-1)+['V']*n


def draw_masks(g,m,mode,rng,bits=1):
    """Masks after all layers except the final layer. Bit r*m+j corresponds to q[r*m+j]."""
    if bits<1 or m%bits or m<1 or g<2 or mode not in ('coherent','mid','cut','deph'):
        raise ValueError('Use a positive row width and at least two rows')
    def sample():
        if hasattr(rng,'getrandbits'):
            return rng.getrandbits(g*m)
        return int.from_bytes(rng.bytes((g*m+7)//8),'little') & ((1 << (g*m))-1)
    layers=layout(g,m)[:-1]
    n=2*(g-1)
    if mode=='deph':
        return [sample() if t!='phase' else 0 for t in layers]
    masks=[0]*len(layers)
    if mode=='mid':
        masks[n-1]=sample()
    if mode=='cut':
        d=m//bits
        for k in range(1,m-1):
            j=(k%d)*bits+k//d
            masks[n+k*(n+2)-1]=sample() & sum(1<<(r*m+j) for r in range(g))
    return masks


def circuit(rows,bits,m,a=.65,u=0.,c=.5,phi=math.pi,masks=None,merge=False):
    """Prepare row labels, alternate exchanges and phases, measure every row once."""
    g=len(rows)
    if any(type(k) is not int for k in (m,bits)) or min(m,bits)<1 or m%bits or g<2:
        raise ValueError('Use at least two rows and a positive multiple of bits for m')
    if any(type(x) is not int or x<0 or x>=1<<m for x in rows):
        raise ValueError('Expected m-bit unsigned integer labels')
    if not all(math.isfinite(t) for t in (a,u,c,phi)):
        raise ValueError('Use finite controls')
    count=len(layout(g,m))-1
    masks=[0]*count if masks is None else list(masks)
    if len(masks)!=count or any(type(x) is not int or x<0 or x>=1<<(g*m) for x in masks):
        raise ValueError(f'Expected {count} masks in row-major order')
    masks.append(0)
    d=m//bits
    js=[(k%d)*bits+k//d for k in range(m)]
    angles=[a*2.**(-u*(k//d)) for k in range(m)]
    if not all(math.isfinite(t) and math.isfinite(t*c) for t in angles):
        raise ValueError('Non-finite angle')
    lines=['OPENQASM 2.0;', 'include "qelib1.inc";', f'qreg q[{g*m}];',f'creg c[{g*m}];']
    for r,x in enumerate(rows):
        lines.extend(f'x q[{r*m+j}];' for j in range(m) if (x>>j)&1)
    slot=0
    def apply_mask():
        nonlocal slot
        w=masks[slot];slot+=1
        if w:
            lines.extend(f'z q[{i}];' for i in range(g*m) if (w>>i)&1)
    def vertical(choices):
        for step,r in enumerate([*range(g-1),*range(g-2,-1,-1)]):
            if merge and step==g-2:
                if masks[slot]:
                    raise ValueError('Cannot merge across a mask at the reversal')
                apply_mask()
                continue
            factor=1. if merge and step==g-1 else .5
            for j,t in choices:
                if t:lines.extend(exchange(r*m+j,(r+1)*m+j,t*factor))
            apply_mask()
    vertical(list(zip(js,angles)))
    for k,(j,h) in enumerate(zip(js,js[1:])):
        t=c*angles[k]
        for r in range(g):
            i,l=r*m+j,r*m+h
            if phi==math.pi:
                lines.append(f'cz q[{i}],q[{l}];')
            elif phi:
                lines.extend([f'u1({phi/2:.17g}) q[{i}];', f'u1({phi/2:.17g}) q[{l}];',
                              f'cx q[{i}],q[{l}];', f'u1({-phi/2:.17g}) q[{l}];',
                              f'cx q[{i}],q[{l}];'])
        apply_mask()
        if t:
            for r in range(g):
                lines.extend(exchange(r*m+j,r*m+h,t))
        apply_mask()
        vertical([(h,t)])
    vertical([(j,-t) for j,t in zip(js,angles)])
    if slot!=len(masks):raise RuntimeError('Internal mask layout error')
    lines.extend(f'measure q[{j}] -> c[{j}];' for j in range(g*m))
    return '\n'.join(lines)+'\n'


def fixtures():
    from itertools import product
    for x in product(range(4),repeat=3):
        yield 'g3_'+''.join(map(str,x)),dict(rows=list(x),m=2,phi=math.pi/2)
    for g in [2,3,4,5,6]:
        for phi,tag in [(math.pi,'pi'),(math.pi/2,'half')]:
            cfg=dict(rows=[(i*i+3*i+1+i//2)%4 for i in range(g)],m=2,a=.79,c=.73,phi=phi)
            for kind in ['coherent','merged','mid','deph']:
                rng=random.Random(18943+g)
                masks=draw_masks(g,2,kind if kind!='merged' else 'coherent',rng)
                yield f'g{g}_{tag}_{kind}',dict(cfg,masks=masks,merge=kind=='merged')
    for m,b,xx in [(3,1,[5,2]),(4,2,[3,8,14]),(3,1,[2,1,6,5]),(6,2,[58,11])]:
        for kind in ['coherent','mid','cut','deph']:
            masks=draw_masks(len(xx),m,kind,random.Random(815+m),b)
            yield f'm{m}_g{len(xx)}_{kind}',dict(rows=xx,bits=b,m=m,a=.86,u=.7,c=-.36,phi=-.81,masks=masks)
    class Ones:
        @staticmethod
        def getrandbits(n):
            return (1<<n)-1
    for kind in ['cut','mid','deph']:
        yield 'all_'+kind,dict(rows=[5,11],m=4,bits=2,masks=draw_masks(2,4,kind,Ones(),2))
    for tag,extra in [('zero_angle',dict(a=0.)),('zero_phase',dict(phi=0.)),('equal',dict(rows=[3,3,3,3])),
                      ('mid_merged',dict(merge=True,masks=draw_masks(4,3,'mid',random.Random(94)))),
                      ('vertical_only',dict(c=0.)),('return',dict(c=0.,phi=0.))]:
        cfg=dict(rows=[3,5,4,2],m=3,phi=math.pi/2)
        cfg.update(extra)
        yield tag,cfg


def build():
    manifest=[]
    for tag,options in fixtures():
        cfg=dict(bits=1,a=.65,u=0.,c=.5,phi=math.pi,merge=False)
        cfg.update(options)
        cfg.setdefault('masks',[0]*(len(layout(len(cfg['rows']),cfg['m']))-1))
        code=circuit(**cfg).encode('ascii')
        f=tag+'.qasm'
        (HERE/f).write_bytes(code)
        manifest.append(dict(file=f,sha256=hashlib.sha256(code).hexdigest(),**cfg))
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=1)+'\n')
    print('Compiled',len(manifest),'circuits.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rows',nargs='+',type=int,default=[0,1,3])
    p.add_argument('--save',action='store_true')
    p.add_argument('--merge',action='store_true')
    for name,v in dict(bits=1,m=2,a=.65,u=0.,c=.5,phi=math.pi).items():
        p.add_argument('--'+name,type=type(v),default=v)
    p.add_argument('--mode',choices=['coherent','mid','cut','deph'],default='coherent')
    p.add_argument('--masks',nargs='+',type=int)
    p.add_argument('--seed',type=int)
    args=vars(p.parse_args())
    if args.pop('save'):
        build()
    else:
        mode,seed=args.pop('mode'),args.pop('seed')
        if args['masks'] is None:
            if mode=='deph' and args['merge']:
                p.error('Full dephasing acts between the two exchanges at the turn')
            args['masks']=draw_masks(len(args['rows']),args['m'],mode,random.Random(seed),args['bits'])
        elif mode!='coherent':
            p.error('Choose one of --masks and --mode')
        print(circuit(**args),end='')
