"""Physical OpenQASM replay checked against a separate path-sum calculation."""
from collections import Counter
from itertools import combinations, product
from math import cos, sin, fsum, isfinite, pi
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


def physical(qasm, m, g):
    """Simulate every physical amplitude. No subspace assumption enters this routine."""
    n, D = g*m, 1 << m
    N = 1 << n
    state = [0.]*N
    state[0] = 1.
    lines = qasm.splitlines()
    require(lines[:4] == ['OPENQASM 2.0;', 'include "qelib1.inc";',
                          f'qreg q[{n}];', f'creg c[{n}];'], 'Bad header')
    require(lines[-n:] == [f'measure q[{j}] -> c[{j}];' for j in range(n)], 'Wrong readout')
    counts = Counter()
    for line in lines[4:-n]:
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
    prob=[abs(z)**2 for z in state]
    pooled=[fsum(v for idx,v in enumerate(prob) for r in range(g)
                 if ((idx>>(r*m))&(D-1))==y)/g for y in range(D)]
    return pooled,state,counts


def packed(rows,m):
    return sum(x<<(m*r) for r,x in enumerate(rows))


def totals(index,g,m):
    return tuple(sum((index>>(r*m+j))&1 for r in range(g)) for j in range(m))


def layers(g,bits,m,a,u,c,phi):
    """Logical layers with independent significance-major coordinate indexing."""
    cols = [j for h in range(bits) for j in range(h,m,bits)]
    angles = {j:a*2**(-u*(j%bits)) for j in cols}
    def block(angles):
        steps = [[(r*m+j,(r+1)*m+j,t/2) for j,t in angles.items()]
                 for r in range(g-1)]
        for step in steps + steps[::-1]:
            yield 'rotation', step
    yield from block(angles)
    for j,h in zip(cols,cols[1:]):
        t = c*angles[j]
        yield 'phase', [(m*r+j,m*r+h,phi) for r in range(g)]
        yield 'rotation', [(m*r+j,m*r+h,t) for r in range(g)]
        yield from block({h:t})
    yield from block({j:-angle for j,angle in angles.items()})


def active(g,m,start):
    return [sum(1<<i for i in cols) for cols in combinations(range(g*m),start.bit_count())]


def apply(state,index,layer,classical=False):
    kind,gates = layer
    if kind=='phase':
        if not classical:
            for word in index:
                t = fsum(a for i,j,a in gates if word & (1<<i) and word & (1<<j))
                if t: state[word] *= exp(1j*t)
        return
    for i,j,angle in gates:
        if not angle: continue
        A,B = 1<<i,1<<j
        u,v = cos(angle),sin(angle)
        for key in index:
            if (key & (A|B)) != B: continue
            other = key ^ (A|B)
            x,y = state[key],state[other]
            if classical:
                state[key],state[other] = u*u*x+v*v*y,v*v*x+u*u*y
            else:
                state[key],state[other] = u*x-v*y,v*x+u*y


def pool(prob,g,m):
    D=1<<m
    weights=[0.]*D
    for word,w in enumerate(prob):
        if w:
            for _ in range(g):
                weights[word & (D-1)] += w/g
                word >>= m
    return weights


def logical(rows,bits,m,a=.65,u=0.,c=.5,phi=pi,masks=None,merge=False):
    """Replay unmerged rotations even for a compiler-merged comparison."""
    g=len(rows)
    start=packed(rows,m)
    index=active(g,m,start)
    state=[0.]*(1<<(g*m))
    state[start]=1.
    ls=list(layers(g,bits,m,a,u,c,phi))
    if masks is None: masks=[0]*(len(ls)-1)
    require(len(masks)==len(ls)-1, 'Wrong number of logical masks')
    for layer,mask in zip(ls,list(masks)+[0]):
        apply(state,index,layer)
        if mask:
            for key in index:
                if (key&mask).bit_count() % 2: state[key] *= -1
    return pool([abs(x)**2 for x in state],g,m),state


def projectors(g,bits,m,ls,mode):
    full=(1<<(g*m))-1
    phases=[i for i,layer in enumerate(ls) if layer[0]=='phase']
    if mode=='coherent': return {}
    if mode=='deph': return {i:full for i,(t,_) in enumerate(ls[:-1]) if t!='phase'}
    if mode=='mid': return {(phases[0] if phases else len(ls)//2)-1:full}
    require(mode=='cut','Unknown mode')
    return {t-1:sum(1<<i for i,_,_ in ls[t][1]) for t in phases[1:]}


def dephased(rows,bits,m,a=.65,u=0.,c=.5,phi=pi,mode='deph'):
    """Exact reference by classical transitions or retaining every projector branch."""
    g=len(rows)
    start=packed(rows,m)
    index=active(g,m,start)
    ls=list(layers(g,bits,m,a,u,c,phi))
    cuts=projectors(g,bits,m,ls,mode)
    state=[0.]*(1<<(g*m))
    state[start]=1.
    if mode=='deph':
        for layer in ls: apply(state,index,layer,classical=True)
        return pool(state,g,m)
    prob=[0.]*len(state)
    def visit(i,psi):
        while i<len(ls):
            apply(psi,index,ls[i])
            i+=1
            if i-1 in cuts:
                mask=cuts[i-1]
                buckets={}
                for word in index:
                    if psi[word]:
                        buckets.setdefault(word&mask,[]).append(word)
                for keys in buckets.values():
                    branch=[0.]*len(state)
                    for word in keys: branch[word]=psi[word]
                    visit(i,branch)
                return
        for word in index: prob[word]+=abs(psi[word])**2
    visit(0,state)
    return pool(prob,g,m)

def run_programs():
    max_amp=max_marginal=max_leak=max_norm=max_bit_error=0.
    programs={}
    manifest=json.loads((HERE/'manifest.json').read_text())
    for cfg in manifest:
        name=cfg.pop('file')
        data=(HERE/name).read_bytes()
        require(hashlib.sha256(data).hexdigest()==cfg.pop('sha256'),'Checksum error '+name)
        m,g,rows=cfg['m'],len(cfg['rows']),cfg['rows']
        a,u,c,phi,bits=(cfg[key] for key in ['a','u','c','phi','bits'])
        actual,state,counts=physical(data.decode('ascii'),m,g)
        ideal,ref=logical(**cfg)
        angle_count = (2*m+(m-1 if c else 0))*(2*(g-1)-int(cfg['merge'])) if a else 0
        links = g*(m-1)
        rotations = angle_count + (links if c*a else 0)
        general = links if phi and phi!=pi else 0
        expected = Counter(cx=4*rotations+2*general,cz=links if phi==pi else 0,
                           u1=3*general,ry=2*rotations,x=packed(rows,m).bit_count(),
                           z=sum(k.bit_count() for k in cfg['masks']))
        require(+expected==counts, 'Resource discrepancy '+name)
        if name.startswith('all_'):
            ls=list(layers(g,bits,m,a,u,c,phi))
            cuts=projectors(g,bits,m,ls,name[4:-5])
            require(cfg['masks']==[cuts.get(k,0) for k in range(len(ls)-1)],'Bad mask schedule '+name)
        charge=packed(rows,m).bit_count()
        leak=fsum(abs(v)**2 for k,v in enumerate(state) if k.bit_count()!=charge)
        norm=abs(1.-fsum(abs(v)**2 for v in state))
        max_leak=max(max_leak,leak)
        max_norm=max(max_norm,norm)
        max_amp=max(max_amp,error(state,ref))
        max_marginal=max(max_marginal,error(actual,ideal))
        order=[j for h in range(bits) for j in range(h,m,bits)]
        predicted=[n/g for n in totals(packed(rows,m),g,m)]
        for j,k in zip(order,order[1:]):
            t=sin(c*a*2**(-u*(j%bits)))**2
            x,y=predicted[j],predicted[k]
            predicted[j],predicted[k]=(1-t)*x+t*y,(1-t)*y+t*x
        measured=[fsum(p for x,p in enumerate(actual) if (x>>j)&1) for j in range(m)]
        max_bit_error=max(max_bit_error,error(measured,predicted))
        programs[name]=dict(pooled=actual,counts=dict(counts))
    require(max(max_amp,max_marginal,max_leak,max_norm,max_bit_error)<1.e-11,'Gate checks failed')
    return dict(circuit_count=len(manifest),max_amp=max_amp,max_marginal=max_marginal,
                max_leakage=max_leak,max_norm=max_norm,max_bit_error=max_bit_error,programs=programs)


def check_masks():
    errs={}
    for mode,rows,m in [('mid',[2,1],2),('cut',[2,5],3),('deph',[2,1],2)]:
        g=len(rows)
        controls=dict(rows=rows,bits=1,m=m,a=.73,u=0.,c=.61,phi=.83)
        target=dephased(**controls,mode=mode)
        ls=list(layers(g,1,m,.73,0.,.61,.83))
        cuts=projectors(g,1,m,ls,mode)
        choices=[]
        for pos,(kind,gates) in enumerate(ls[:-1]):
            mask=cuts.get(pos,0)
            if mode=='deph' and mask:
                # On a diagonal input each disjoint exchange can add coherence
                # only within its own 01,10 pair. Randomize one endpoint.
                mask=sum(1<<i for i,_,_ in gates)
            active_bits=[b for b in range(m*g) if (mask>>b)&1]
            choices.append([sum((v<<i) for v,i in zip(values,active_bits))
                            for values in product((0,1),repeat=len(active_bits))])
        avg=[0.]*(1<<m)
        for n,masks in enumerate(product(*choices),1):
            out,_=logical(**controls,masks=masks)
            avg=[x+y for x,y in zip(avg,out)]
        diff=error([x/n for x in avg],target)
        require(diff<1.e-11,'Mask average failed '+mode)
        errs[mode]=dict(error=diff,n=n)
    return errs


def row_only():
    rows,m=[3,5,4,2],3
    a=.65
    g=len(rows)
    start=packed(rows,m)
    state=[0.]*(1<<(g*m))
    state[start]=1.
    index=active(g,m,start)
    # Rearrange independent columns and fuse the two steps at each turn.
    def all_columns(sign):
        for col in range(m):
            for r in [*range(g-1),*range(g-3,-1,-1)]:
                q=r*m+col
                t=sign*a*(1 if r==g-2 else .5)
                apply(state,index,('rotation',[(q,q+m,t)]))
    all_columns(+1)
    for key in index:
        pairs=0
        for r in range(g):
            x=(key>>(r*m))&7
            pairs+=(x & (x>>1)).bit_count()
        state[key] *= 1j**pairs
    all_columns(-1)
    _,ref=logical(rows,1,m,a=a,c=0.,phi=pi/2)
    err=error(state,ref)
    require(err<1.e-12,'The c=0 limit changed')
    return err


def product_means():
    probs=[.1,.9,.35,.65]
    m,g,bits=4,2,2
    order=[0,2,1,3]
    a,u,c=.65,.6,.5
    predicted=probs.copy()
    for j,k in zip(order,order[1:]):
        t=sin(c*a*2**(-u*(j%bits)))**2
        x,y=predicted[j],predicted[k]
        predicted[j],predicted[k]=(1-t)*x+t*y,(1-t)*y+t*x
    errors={}
    for phi in [0.,1.37,pi]:
        means=[0.]*m
        for rows in product(range(1<<m),repeat=g):
            mass=1.
            for x in rows:
                for j,p in enumerate(probs):
                    mass *= p if (x>>j)&1 else 1-p
            out,_=logical(rows,bits,m,a,u,c,phi)
            for j in range(m):
                means[j]+=mass*fsum(p for y,p in enumerate(out) if (y>>j)&1)
        errors[str(phi)]=error(means,predicted)
    require(max(errors.values())<1.e-12,'Product-population transfer failed')
    return dict(probs=probs,predicted=predicted,error=errors)


def run():
    results=run_programs()
    results['mask_averaging']=check_masks()
    results['row_only_error']=row_only()
    results['population_mean_check']=product_means()
    inputs=dict(rows=[3,5,4,2],bits=1,m=3,phi=pi/2)
    out,state=logical(**inputs)
    moved=fsum(abs(x)**2 for w,x in enumerate(state) if totals(w,4,3)!=(2,2,2))
    modes={m:error(out,dephased(**inputs,mode=m)) for m in ('mid','cut','deph')}
    modes['phase_zero']=error(out,logical(**{**inputs,'phi':0.})[0])
    require(min(modes.values())>1.e-3 and moved>1.e-3,'Expected nontrivial signal')
    results['witness']=dict(inputs=inputs,max_changes=modes,probability_column_totals_change=moved)
    return results


if __name__=='__main__':
    require(sys.argv[1:] in ([],['--save']), 'Usage: python -I verify.py [--save]')
    results=run()
    path=HERE/'verified.json'
    if '--save' in sys.argv:
        path.write_text(json.dumps(results,indent=2)+'\n')
    else:
        recorded=json.loads(path.read_text())['programs']
        require(recorded.keys()==results['programs'].keys(),'Fixture set changed')
        for k,x in results['programs'].items():
            require(x['counts']==recorded[k]['counts'] and error(x['pooled'],recorded[k]['pooled'])<1e-11,
                    'Recorded output changed for '+k)
    print(json.dumps({k:v for k,v in results.items() if k!='programs'},indent=2))
