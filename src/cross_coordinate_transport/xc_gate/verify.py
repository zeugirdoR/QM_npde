"""Physical OpenQASM replay checked against a separate path-sum calculation."""
from collections import Counter
from math import cos, sin, fsum, sqrt, isfinite, pi
from cmath import exp
from pathlib import Path
import hashlib
import json
import re
import sys

HERE = Path(__file__).resolve().parent


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def error(u, v):
    require(len(u) == len(v), 'Vector lengths disagree')
    return max(abs(a-b) for a, b in zip(u, v))


def csum(it):
    vals = list(it)
    return complex(fsum(x.real for x in vals), fsum(x.imag for x in vals))


def physical(qasm, m):
    """Simulate every physical amplitude. No subspace assumption enters this routine."""
    n, D = 2*m, 1 << m
    N = D*D
    state = [0.]*N
    state[0] = 1.
    lines = qasm.splitlines()
    require(lines[:4] == ['OPENQASM 2.0;', 'include "qelib1.inc";',
                          f'qreg q[{n}];', f'creg c[{m}];'], 'Bad header')
    require(lines[-m:] == [f'measure q[{j}] -> c[{j}];' for j in range(m)], 'Wrong readout')
    counts = Counter()
    for line in lines[4:-m]:
        cmd = re.fullmatch(r'(cx|cz) q\[(\d+)\],q\[(\d+)\];', line)
        if cmd:
            tag, i, j = cmd.groups()
            require(int(i) != int(j) and max(int(i), int(j)) < n, 'Invalid two-qubit operation')
            c, b = 1 << int(i), 1 << int(j)
            if tag == 'cx':
                for h in range(0, N, b*2):
                    for k in range(h, h+b):
                        if k & c:
                            state[k], state[k+b] = state[k+b], state[k]
            else:
                for h in range(b, N, b*2):
                    for k in range(h, h+b):
                        if k & c:
                            state[k] = -state[k]
        else:
            cmd = re.fullmatch(r'(x|z|ry|u1)(?:\(([-+0-9.eE]+)\))? q\[(\d+)\];', line)
            require(cmd is not None, 'Unknown instruction '+line)
            tag, t, i = cmd.groups()
            require(int(i) < n and (t is not None) == (tag in ('ry', 'u1')), 'Invalid single-qubit operation')
            b = 1 << int(i)
            if tag in ('z', 'u1'):
                factor = -1 if tag == 'z' else exp(1j*float(t))
                for h in range(b, N, 2*b):
                    for k in range(h, h+b):
                        state[k] *= factor
            elif tag == 'x':
                for h in range(0, N, 2*b):
                    for k in range(h, h+b):
                        state[k], state[k+b] = state[k+b], state[k]
            else:
                require(isfinite(float(t)), 'Non-finite angle')
                c, s = cos(float(t)/2), sin(float(t)/2)
                for h in range(0, N, 2*b):
                    for k in range(h, h+b):
                        u, v = state[k], state[k+b]
                        state[k], state[k+b] = c*u-s*v, s*u+c*v
        counts[tag] += 1
    # Sum over every B. Amplitude outside any expected sector still counts.
    q = [fsum(abs(v)**2 for v in state[y::D]) for y in range(D)]
    return q, state, counts


def path_order(m,bits):
    # Enumerate bit significance, then coordinates, then registers.
    return [j+r*m for significance in range(bits)
            for j in range(significance,m,bits) for r in range(2)]


def evolution(x,xp,m,bits=1,a=.65,u=0.,L=2,kappa=1.,phi=pi,masks=None,channel='coherent'):
    """Apply gates in chain indexing, with only the total excitation number fixed."""
    order = path_order(m,bits)
    D = 1 << m
    def tochain(k):
        return sum(((k>>j)&1)<<i for i,j in enumerate(order))
    def fromchain(k):
        return sum(((k>>i)&1)<<j for i,j in enumerate(order))
    where=tochain(x+xp*D)
    sector=[h for h in range(D**2) if h.bit_count()==where.bit_count()]
    v={h:float(h==where) for h in sector}
    masks=[0]*(2*L-1) if masks is None else [tochain(mask) for mask in masks]
    for step,ell in enumerate([*range(L),*reversed(range(L))]):
        for i in range(ell%2,2*m-1,2):
            j = order[i]%m
            theta = a*(1+.35*sin(ell*(i+1)))*(kappa if ell%2 else 1.)*2.**(-u*(j%bits))
            c,s=cos(theta),sin(theta)*(1 if step<L else -1)
            for h in sector:
                if (h>>i)&3!=2:
                    continue
                g=h^(3<<i)
                p,q=v[h],v[g]
                if channel=='deph':
                    v[h],v[g]=c*c*p+s*s*q,s*s*p+c*c*q
                else:
                    v[h],v[g]=c*p-s*q,s*p+c*q
        if step==L-1 and channel!='deph':
            for h in sector:
                k=(h&(h>>1)).bit_count()
                v[h]*=exp(1j*phi*k)
        if step<len(masks) and masks[step]:
            for h in sector:
                if (h&masks[step]).bit_count()%2:
                    v[h]=-v[h]
    state=[0.]*(D*D)
    for h in sector:
        state[fromchain(h)]=v[h]
    out=[fsum((p if channel=='deph' else abs(p)**2) for p in state[j::D]) for j in range(D)]
    return out,state


def logical(x,xp,m,bits=1,a=.65,u=0.,L=2,kappa=1.,phi=pi,masks=None):
    return evolution(x,xp,m,bits,a,u,L,kappa,phi,masks)


def fully_dephased(x,xp,m,bits=1,a=.65,u=0.,L=2,kappa=1.,phi=pi,**kw):
    return evolution(x,xp,m,bits,a,u,L,kappa,phi,channel='deph')[0]


def validate(cfg,code):
    args={k:v for k,v in cfg.items() if k not in ('file','sha256')}
    p,h,counts=physical(code,cfg['m'])
    q,psi=logical(**args)
    m,x,xp,L=(cfg[k] for k in ['m','x','xp','L'])
    num=x.bit_count()+xp.bit_count()
    leakage=fsum(abs(v)**2 for i,v in enumerate(h) if i.bit_count()!=num)
    R=m*L-L//2
    general=(2*m-1) if cfg['phi'] not in (0.,pi) else 0
    wanted=Counter(x=num,ry=4*R,cx=8*R+2*general,
                   cz=(2*m-1 if cfg['phi']==pi else 0),u1=3*general,
                   z=sum(v.bit_count() for v in cfg['masks']))
    require(counts==wanted,'Incorrect counts for '+cfg['file'])
    diff=max(abs(fsum(p)-1),leakage,error(q,p),error(h,psi))
    require(diff<2e-12,'Logical versus physical discrepancy in '+cfg['file'])
    if (not cfg['phi'] or not cfg['a']) and not any(cfg['masks']):
        require(abs(p[x]-1.)<2e-12,'Failed echo reversal')
    return dict(probabilities=p,counts=dict(counts),leakage=leakage,max_error=diff)


def tv(p,q):
    return .5*fsum(abs(v-w) for v,w in zip(p,q))


def mean(rows):
    return [fsum(col)/len(rows) for col in zip(*rows)]


def main(save=False):
    rows=json.loads((HERE/'manifest.json').read_text())
    programs={}
    for cfg in rows:
        name=cfg['file']
        require(name not in programs,'Repeated file name')
        code=(HERE/name).read_bytes()
        require(hashlib.sha256(code).hexdigest()==cfg['sha256'],'Broken hash '+name)
        programs[name]=validate(cfg,code.decode('ascii'))
    def get(key):
        return programs[key+'.qasm']['probabilities']
    ret={}
    for tag in ['pi','half']:
        p=get(f'mid_{tag}_00')
        q=mean([get(f'mid_{tag}_{i:02}') for i in range(16)])
        f=fully_dephased(1,1,2)
        require(error(q,f)<2e-12,'Mask average on equal pair did not agree with stochastic law')
        require(abs(get('echo_'+tag+'_uncrossed')[1]-1.)<2e-12,'No-transport check failed')
        _,v,_=physical((HERE/f'mid_{tag}_00.qasm').read_text(),2)
        occ=[fsum(abs(h)**2 for i,h in enumerate(v) if ((i>>1)&1)+((i>>3)&1)==j) for j in range(3)]
        require(occ[1]>.45 and occ[2]<2.e-12,'Cross-coordinate witness missing')
        ret[tag]=dict(coherent=p,midpoint=q,full=f,TV_midpoint=tv(p,q),
            prob_A1=p[2]+p[3],occupancy_coordinate_1=occ)
    # The two-layer forward network crosses every edge at most once.
    # Average exactly over every 4-bit mask on all 3 internal boundaries.
    from itertools import product
    masks=[logical(1,2,2,masks=seq)[0] for seq in product(range(16),repeat=3)]
    mid=mean([logical(1,2,2,masks=[0,z,0])[0] for z in range(16)])
    q=mean(masks);f=fully_dephased(1,2,2)
    require(error(q,f)<2e-12,'Full mask average failed')
    deph=dict(measured=mean(masks),analytic=f,midpoint=mid,error=error(q,f),TV_mid_full=tv(mid,f))
    require(tv(mid,f)<2.e-12,'Two-layer midpoint should agree with full dephasing')
    deepmid=mean([get(f'deeper_mid_{z:02}') for z in range(16)])
    deepfull=fully_dephased(1,2,2,L=3)
    deph['L3_midpoint'],deph['L3_full'],deph['L3_TV']=deepmid,deepfull,tv(deepmid,deepfull)
    require(tv(deepmid,deepfull)>.25,'Three-layer controls should separate')
    # A nonlinear law must differ from the linear interpolation of its point-mass outputs.
    direct=mean([get(f'pair_{x}_{y}') for x in [0,3] for y in [0,3]])
    linear=mean([get('pair_0_0'),get('pair_3_3')])
    iid=dict(output=direct,linear=linear,TV=tv(direct,linear))
    require(iid['TV']>.45,'Failed the iid mixture witness')
    # Uniform independent input on two rows is fixed by unitarity.
    uni=mean([get(f'pair_{x}_{y}') for x in range(4) for y in range(4)])
    require(error(uni,[.25]*4)<2e-12,'Uniform input moved')
    data=dict(programs=programs,transport=ret,full_masks=deph,iid=iid)
    path=HERE/'verified.json'
    if save:
        path.write_text(json.dumps(data,indent=1)+'\n')
    else:
        ref=json.loads(path.read_text())
        require(programs.keys()==ref['programs'].keys(),'Programs changed')
        for name,row in programs.items():
            b=ref['programs'][name]
            require(error(row['probabilities'],b['probabilities'])<2.e-12,'Output changed')
            require(row['counts']==b['counts'],'Circuit sizes changed')
        require(error(iid['output'],ref['iid']['output'])<2.e-12,'Mixture changed')
        for tag in ret:
            for key in ['coherent','midpoint','full','occupancy_coordinate_1']:
                require(error(ret[tag][key],ref['transport'][tag][key])<2.e-12,'Transport witness changed')
    print(len(rows),'programs verified. Maximum error',max(r['max_error'] for r in programs.values()),
          'maximum leakage',max(r['leakage'] for r in programs.values()))
    for tag,row in ret.items():
        print(tag,row)
    print('Full masks',deph)
    print('IID',iid)

if __name__=='__main__':
    main('--save' in sys.argv)
