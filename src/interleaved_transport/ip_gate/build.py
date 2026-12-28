"""Compile interleaved nonlinear Droplet transport into OpenQASM 2."""
import argparse, hashlib, json, math, random
from pathlib import Path

HERE = Path(__file__).resolve().parent


def row_label(row, bits):
    """Encode a unit-cube observation, low-index coordinates first."""
    if type(bits) is not int or bits < 1 or len(row) == 0 or not all(0 <= v < 1 for v in row):
        raise ValueError('Use nonempty [0,1) coordinates and a positive bit count')
    return sum(int(v*(1 << bits)) << (j*bits) for j, v in enumerate(row))


def draw_masks(m, K, mode, rng):
    """Fresh random Z strings. Integers occupy the physical register order A then B."""
    if mode not in ['coherent', 'mid', 'deph', 'stages']:
        raise ValueError('Expected coherent, mid, stages or deph mode')
    def sample():
        if hasattr(rng, 'getrandbits'):
            return rng.getrandbits(2*m)
        # A NumPy Generator can supply bit strings wider than a native integer.
        return int.from_bytes(rng.bytes((2*m+7)//8), 'little') & ((1 << (2*m))-1)
    return [sample() if mode == 'deph' or (mode == 'mid' and i % 4 == 1) or (mode == 'stages' and i % 4 == 3) else 0
            for i in range(4*K-1)]


def exchange(i, j, t):
    """Leave 00 and 11 fixed, rotate 01 and 10 by t."""
    return [f'cx q[{i}],q[{j}];',
            f'ry({t:.17g}) q[{i}];',
            f'cx q[{j}],q[{i}];',
            f'ry({-t:.17g}) q[{i}];',
            f'cx q[{j}],q[{i}];',
            f'cx q[{i}],q[{j}];']


def circuit(x, xp, m, bits=1, a=.65, u=0., K=2, phi=math.pi, masks=None):
    """Prepare two row labels, apply K interleaved transport echoes and read out every A bit."""
    if any(type(k) is not int for k in (x,xp,m,bits,K)) or min(m,bits,K) < 1 or m % bits:
        raise ValueError('Use integer labels and a positive multiple of bits for m')
    if not all(0 <= z < 1 << m for z in (x,xp)):
        raise ValueError('The two inputs must fit in their registers')
    if not all(math.isfinite(v) for v in (a,u,phi)):
        raise ValueError('Angles and exponents must be finite')
    masks = [0]*(4*K-1) if masks is None else list(masks)
    if len(masks) != 4*K-1 or any(type(v) is not int or not 0 <= v < 1 << (2*m) for v in masks):
        raise ValueError('Use one 2m-bit integer per internal boundary')
    d = m//bits
    chain = [(j%d)*bits+j//d+r*m for j in range(m) for r in (0,1)]
    out = ['OPENQASM 2.0;', 'include "qelib1.inc";', f'qreg q[{2*m}];', f'creg c[{m}];']
    out.extend(f'x q[{j}];' for j in range(2*m) if (x | (xp << m)) >> j & 1)
    for step in range(4*K):
        r, leg = divmod(step, 4)
        parity = int(leg in (1, 2))
        for i in range(parity, 2*m-1, 2):
            t = a*2.**(-u*(i//(2*d)))*(1.+.35*math.sin((2*r+parity)*(i+1)))
            if r % 2 and not parity:
                t = -t
            if not math.isfinite(t):
                raise ValueError('Non-finite mixing angle')
            out.extend(exchange(chain[i], chain[i+1], t if leg < 2 else -t))
        if leg == 1:
            for i, j in zip(chain, chain[1:]):
                if phi == math.pi:
                    out.append(f'cz q[{i}],q[{j}];')
                elif phi:
                    out.extend([f'u1({phi/2:.17g}) q[{i}];', f'u1({phi/2:.17g}) q[{j}];',
                                f'cx q[{i}],q[{j}];', f'u1({-phi/2:.17g}) q[{j}];',
                                f'cx q[{i}],q[{j}];'])
        if step < 4*K-1:
            out.extend(f'z q[{j}];' for j in range(2*m) if masks[step] >> j & 1)
    out.extend(f'measure q[{j}] -> c[{j}];' for j in range(m))
    return '\n'.join(out)+'\n'


def examples():
    for x in range(4):
        for xp in range(4):
            yield f'pair_{x}_{xp}', dict(m=2,x=x,xp=xp)
    for phase, tag in [(math.pi,'pi'),(math.pi/2,'half')]:
        for x, xp in [(1,1), (1,2)]:
            for K in (1,2,4):
                yield f'm2_{x}_{xp}_{tag}_K{K}', dict(m=2,x=x,xp=xp,K=K,phi=phase)
        for mode in ['mid','deph']:
            rng=random.Random(7874)
            for k in range(8):
                yield f'{mode}_{tag}_{k:02}', dict(m=2,x=1,xp=2,phi=phase,masks=draw_masks(2,2,mode,rng))
        for m,b,x,y in [(3,1,0,7),(4,2,9,6),(6,2,12,41)]:
            for K in [1,2,m]:
                yield f'm{m}_{tag}_K{K}', dict(m=m,bits=b,x=x,xp=y,phi=phase,K=K,a=.8,u=.25)
    for name,args in [('agreed',dict(x=9,xp=9)), ('same_weights',dict(x=5,xp=10,bits=1)),
                      ('odd',dict(K=5)), ('zero_phase',dict(phi=0.)), ('zero_angle',dict(a=0.)),
                      ('full_mask',dict(masks=draw_masks(4,8,'deph',random.Random(57146)))),
                      ('mid_mask',dict(masks=draw_masks(4,8,'mid',random.Random(57146)))),
                      ('negative',dict(phi=-.72))]:
        cfg=dict(m=4,bits=2,x=3,xp=10,K=8,a=.51,u=.8,phi=math.pi/2)
        cfg.update(args)
        yield 'm4_'+name, cfg


def build():
    manifest=[]
    for tag, changes in examples():
        cfg = dict(bits=1,a=.65,u=0.,K=2,phi=math.pi)
        cfg.update(changes)
        cfg.setdefault('masks',[0]*(4*cfg['K']-1))
        code=circuit(**cfg).encode('ascii')
        name=tag+'.qasm'
        (HERE/name).write_bytes(code)
        manifest.append(dict(file=name,sha256=hashlib.sha256(code).hexdigest(),**cfg))
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=1)+'\n')
    print('Compiled',len(manifest),'programs.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--save',action='store_true')
    for name, v in dict(x=1,xp=1,m=2,bits=1,a=.65,u=0.,K=2,phi=math.pi).items():
        p.add_argument('--'+name,type=type(v),default=v)
    p.add_argument('--masks',nargs='+',type=int)
    p.add_argument('--mode',choices=['coherent','mid','deph','stages'],default='coherent')
    p.add_argument('--seed',type=int)
    args=vars(p.parse_args())
    if args.pop('save'):
        build()
    else:
        mode,seed=args.pop('mode'),args.pop('seed')
        if args['masks'] is None:
            args['masks']=draw_masks(args['m'],args['K'],mode,random.Random(seed))
        elif mode!='coherent':
            p.error('Choose --masks or --mode, not both')
        print(circuit(**args),end='')
