"""Generate collective observations, occupation phases and unconditional readout in OpenQASM 2."""
import argparse, hashlib, json, math, random
from pathlib import Path

HERE = Path(__file__).resolve().parent


def row_label(row, bits):
    """Quantize a point in the half-open unit cube, first coordinate least significant."""
    if type(bits) is not int or bits < 1 or not len(row) or not all(0 <= v < 1 for v in row):
        raise ValueError('Use finite coordinates in [0,1) and a positive number of bits')
    return sum(int(v*(1 << bits)) << (j*bits) for j, v in enumerate(row))


def draw_masks(g, m, mode, rng):
    """One integer mask per internal vertical-layer boundary, in physical row-major order."""
    if min(g,m) < 1 or g < 2 or mode not in ('coherent','mid','deph'):
        raise ValueError('Expected g >= 2, m >= 1 and mode coherent, mid or deph')
    def sample():
        if hasattr(rng,'getrandbits'):
            return rng.getrandbits(g*m)
        return int.from_bytes(rng.bytes((g*m+7)//8),'little') & ((1 << (g*m))-1)
    return [sample() if mode=='deph' or (mode=='mid' and j==2*(g-1)-1) else 0
            for j in range(4*(g-1)-1)]


def exchange(i,j,t):
    """In the ordered basis 01,10, rotate by rows (cos,-sin) and (sin,cos)."""
    return [f'cx q[{i}],q[{j}];', f'ry({t:.17g}) q[{i}];',
            f'cx q[{j}],q[{i}];', f'ry({-t:.17g}) q[{i}];',
            f'cx q[{j}],q[{i}];', f'cx q[{i}],q[{j}];']


def circuit(rows,bits,m,a=.65,u=0.,phi=math.pi,masks=None,merge=False):
    """Prepare g rows of m bits. Measure every bit exactly once, after every interaction."""
    g=len(rows)
    if any(type(k) is not int for k in (m,bits)) or min(m,bits)<1 or m%bits or g<2:
        raise ValueError('Use >= 2 row labels and a positive multiple of bits for m')
    if any(type(x) is not int or x<0 or x>=1<<m for x in rows):
        raise ValueError('Use m-bit unsigned integer labels')
    if not all(math.isfinite(t) for t in (a,u,phi)):
        raise ValueError('Use finite angles and scaling exponents')
    masks=[0]*(4*(g-1)-1) if masks is None else list(masks)
    if len(masks)!=4*(g-1)-1 or any(type(x) is not int or x<0 or x>=1<<(g*m) for x in masks):
        raise ValueError('Expected 4(g-1)-1 masks in row-major order')
    if merge and (masks[g-2] or masks[3*(g-1)-1]):
        raise ValueError('Cannot merge across dephasing at a sweep reversal')
    d=m//bits
    js=[(k%d)*bits+k//d for k in range(m)]
    angles=[a*.5*2.**(-u*(k//d)) for k in range(m)]
    if not all(math.isfinite(t) and math.isfinite(t*2) for t in angles):
        raise ValueError('Non-finite exchange angle')
    lines=['OPENQASM 2.0;', 'include "qelib1.inc";', f'qreg q[{g*m}];',f'creg c[{g*m}];']
    for r,x in enumerate(rows):
        lines.extend(f'x q[{r*m+j}];' for j in range(m) if (x>>j)&1)
    order=list(range(g-1))+list(reversed(range(g-1)))
    for z,sign in enumerate([1,-1]):
        for step,r in enumerate(order):
            if merge and step==g-2:
                continue
            factor=sign*(2 if merge and step==g-1 else 1)
            for j,t in zip(js,angles):
                lines.extend(exchange(r*m+j,(r+1)*m+j,t*factor))
            idx=z*len(order)+step
            if idx<len(masks) and masks[idx]:
                lines.extend(f'z q[{h}];' for h in range(g*m) if (masks[idx]>>h)&1)
        if z==0 and phi:
            for r in range(g):
                for left,right in zip(js,js[1:]):
                    i,j=r*m+left,r*m+right
                    if phi==math.pi:
                        lines.append(f'cz q[{i}],q[{j}];')
                    else:
                        lines.extend([f'u1({phi/2:.17g}) q[{i}];', f'u1({phi/2:.17g}) q[{j}];',
                                      f'cx q[{i}],q[{j}];',f'u1({-phi/2:.17g}) q[{j}];',
                                      f'cx q[{i}],q[{j}];'])
    lines.extend(f'measure q[{j}] -> c[{j}];' for j in range(g*m))
    return '\n'.join(lines)+'\n'


def fixtures():
    from itertools import product
    for x in product(range(4),repeat=3):
        yield 'g3_'+''.join(map(str,x)),dict(rows=list(x),m=2,phi=math.pi/2)
    for g in [2,3,4,5,6]:
        for phi,tag in [(math.pi,'pi'),(math.pi/2,'half')]:
            cfg=dict(rows=[(i*i+3*i+1+i//2)%4 for i in range(g)],m=2,a=.79,phi=phi)
            for kind in ['coherent','merged','mid','deph']:
                rng=random.Random(18943+g)
                masks=draw_masks(g,2,kind if kind!='merged' else 'coherent',rng)
                yield f'g{g}_{tag}_{kind}',dict(cfg,masks=masks,merge=kind=='merged')
    for m,b,xx in [(4,2,[3,8,14]),(3,1,[2,1,6,5]),(6,2,[58,11])]:
        for kind in ['coherent','mid','deph']:
            masks=draw_masks(len(xx),m,kind,random.Random(815+m))
            yield f'm{m}_g{len(xx)}_{kind}',dict(rows=xx,bits=b,m=m,a=.86,u=.7,phi=-.81,masks=masks)
    for tag,extra in [('zero_angle',dict(a=0.)),('zero_phase',dict(phi=0.)),('equal',dict(rows=[3,3,3,3])),
                      ('mid_merged',dict(merge=True,masks=draw_masks(4,3,'mid',random.Random(94))))]:
        cfg=dict(rows=[3,5,4,2],m=3,phi=math.pi/2)
        cfg.update(extra)
        yield tag,cfg


def build():
    manifest=[]
    for tag,options in fixtures():
        cfg=dict(bits=1,a=.65,u=0.,phi=math.pi,merge=False)
        cfg.update(options)
        cfg.setdefault('masks',[0]*(4*(len(cfg['rows'])-1)-1))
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
    for name,v in dict(bits=1,m=2,a=.65,u=0.,phi=math.pi).items():
        p.add_argument('--'+name,type=type(v),default=v)
    p.add_argument('--mode',choices=['coherent','mid','deph'],default='coherent')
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
            args['masks']=draw_masks(len(args['rows']),args['m'],mode,random.Random(seed))
        elif mode!='coherent':
            p.error('Choose one of --masks and --mode')
        print(circuit(**args),end='')
