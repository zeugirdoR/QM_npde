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


def evolution(x,xp,m,bits=1,a=.65,u=0.,K=2,phi=pi,masks=None,channel='coherent',
              reverse=False,start=0,stop=None):
    """Evolve a fixed-charge sector in chain order. Optional segment bounds count layers."""
    order = path_order(m,bits)
    D = 1 << m
    def tochain(k):
        return sum(((k>>j)&1)<<i for i,j in enumerate(order))
    def fromchain(k):
        return sum(((k>>i)&1)<<j for i,j in enumerate(order))
    where=tochain(x+xp*D)
    sector=[h for h in range(D**2) if h.bit_count()==where.bit_count()]
    v={h:float(h==where) for h in sector}
    masks=[0]*(4*K-1) if masks is None else [tochain(mask) for mask in masks]
    schedule=[(r,p,s) for r in (reversed(range(K)) if reverse else range(K))
              for p,s in ((0,1),(1,1),(1,-1),(0,-1))]
    for step,(r,parity,sign) in list(enumerate(schedule))[start:stop]:
        for i in range(parity,2*m-1,2):
            j = order[i]%m
            theta=a*(1+.35*sin((2*r+parity)*(i+1)))*2.**(-u*(j%bits))
            c,s=cos(theta),sin(theta)*sign*(-1)**(r*(1-parity))
            for h in sector:
                if (h>>i)&3!=2:
                    continue
                g=h^(3<<i)
                p,q=v[h],v[g]
                if channel=='deph':
                    v[h],v[g]=c*c*p+s*s*q,s*s*p+c*c*q
                else:
                    v[h],v[g]=c*p-s*q,s*p+c*q
        if step%4==1 and channel!='deph':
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


def logical(x,xp,m,bits=1,a=.65,u=0.,K=2,phi=pi,masks=None):
    return evolution(x,xp,m,bits,a,u,K,phi,masks)


def fully_dephased(x,xp,m,bits=1,a=.65,u=0.,K=2,phi=pi,**kw):
    return evolution(x,xp,m,bits,a,u,K,phi,channel='deph')[0]


def segmented(x,xp,m,bits=1,a=.65,u=0.,K=2,phi=pi,mode='mid'):
    """Independent stochastic kernels obtained by squaring complete segments."""
    D=1<<m
    boundaries={'mid':list(range(2,4*K,4)), 'deph':list(range(1,4*K)),
                'stages':list(range(4,4*K,4))}[mode]
    p=[float(i==x+xp*D) for i in range(D*D)]
    left=0
    for right in boundaries+[4*K]:
        q=[0.]*(D*D)
        for j,v in enumerate(p):
            if v:
                psi=evolution(j%D,j//D,m,bits,a,u,K,phi,start=left,stop=right)[1]
                for i,h in enumerate(psi):
                    q[i]+=v*abs(h)**2
        p,left=q,right
    return [fsum(p[j::D]) for j in range(D)]

def validate(cfg,code):
    args={k:v for k,v in cfg.items() if k not in ('file','sha256')}
    p,h,counts=physical(code,cfg['m'])
    q,psi=logical(**args)
    m,x,xp,K=(cfg[k] for k in ['m','x','xp','K'])
    num=x.bit_count()+xp.bit_count()
    leakage=fsum(abs(v)**2 for i,v in enumerate(h) if i.bit_count()!=num)
    R=K*(2*m-1)
    general=R if cfg['phi'] not in (0.,pi) else 0
    wanted=Counter(x=num,ry=4*R,cx=8*R+2*general,
                   cz=(R if cfg['phi']==pi else 0),u1=3*general,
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
    from itertools import product
    ret={}
    for tag,angle in [('pi',pi),('half',pi/2)]:
        args=dict(x=1,xp=1,m=2,phi=angle)
        p=get(f'm2_1_1_{tag}_K2')
        rev=evolution(**args,reverse=True)[0]
        mid=segmented(**args)
        stages=segmented(**args,mode='stages')
        full=fully_dephased(**args)
        avgmid=mean([logical(**args,masks=[0,h,0,0,0,j,0])[0]
                     for h,j in product(range(16),repeat=2)])
        avgstages=mean([logical(**args,masks=[0,0,0,h,0,0,0])[0] for h in range(16)])
        require(error(mid,avgmid)<2.e-12,'Midpoint masks failed')
        require(error(stages,avgstages)<2.e-12,'Stage-boundary mask failed')
        require(error(full,segmented(**args,mode='deph'))<2.e-12,'Dephased swaps failed')
        require(tv(mid,full)>.08,'Midpoint and layer masks should separate')
        require(tv(rev,p)>.04,'The stage order must affect A')
        require(tv(stages,p)>.18,'Interstage interference missing')
        ret[tag]=dict(coherent=p,reverse=rev,midpoint=mid,full=full,stages=stages,
            TV_mid_full=tv(mid,full),TV_order=tv(p,rev),TV_interstage=tv(p,stages),
            midpoint_mask_error=error(mid,avgmid),stage_mask_error=error(stages,avgstages))
    # Single-stage all-mask test. One K=1 program admits 16^3 mask sequences.
    tmp=mean([logical(1,2,2,K=1,masks=z)[0] for z in product(range(16),repeat=3)])
    f=fully_dephased(1,2,2,K=1)
    require(error(f,tmp)<2.e-12,'Single-stage full mask average failed')
    require(error(f,segmented(1,2,2,K=1))<2.e-12,'K=1 controls should agree')
    # The four equally weighted ordered pairs give the population rule for this law.
    pairs=[(x,y) for x in [0,3] for y in [0,3]]
    direct=mean([get(f'pair_{x}_{y}') for x,y in pairs])
    linear=mean([get('pair_0_0'),get('pair_3_3')])
    stage=mean([segmented(x,y,2,mode='stages') for x,y in pairs])
    iid=dict(output=direct,linear=linear,TV=tv(direct,linear),stages=stage,
             TV_interstage=tv(direct,stage))
    require(iid['TV']>.05 and iid['TV_interstage']>.05,'No detectable iid effect')
    uni=mean([get(f'pair_{x}_{y}') for x in range(4) for y in range(4)])
    require(error(uni,[.25]*4)<2e-12,'Uniform input moved')
    data=dict(programs=programs,transport=ret,full_mask_error=error(tmp,f),iid=iid)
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
            for key in ['coherent','midpoint','full','stages','reverse']:
                require(error(ret[tag][key],ref['transport'][tag][key])<2.e-12,'Transport witness changed')
    print(len(rows),'programs verified. Maximum error',max(r['max_error'] for r in programs.values()),
          'maximum leakage',max(r['leakage'] for r in programs.values()))
    for tag,row in ret.items():
        print(tag,row)
    print('Single-stage full mask error',error(tmp,f))
    print('IID',iid)

if __name__=='__main__':
    main('--save' in sys.argv)
