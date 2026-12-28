"""Physical OpenQASM replay checked against a separate path-sum calculation."""
from collections import Counter
from itertools import product
from math import comb, cos, sin, fsum, sqrt, isfinite, pi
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


def propagate(rows,bits,m,a=.65,u=0.,phi=pi,masks=None,merge=False,mode='coherent',segment='both'):
    """Rotate the product of the column charge sectors. No OpenQASM parsing."""
    g=len(rows);D=1<<m
    # Sector words are tuples of masks down each packed-bit column, low row first.
    input_word=tuple(sum(((x>>j)&1)<<r for r,x in enumerate(rows)) for j in range(m))
    branches=[[a for a in range(1<<g) if a.bit_count()==b.bit_count()] for b in input_word]
    cur={w:float(w==input_word) for w in product(*branches)}
    sequence=[j for h in range(bits) for j in range(h,m,bits)]
    def index(w):
        return sum(((v>>r)&1)<<(r*m+j) for j,v in enumerate(w) for r in range(g))
    idx={w:index(w) for w in cur}
    def vertical(half):
        for step in range(2*(g-1)):
            r=min(step,2*g-3-step)
            for j in range(m):
                ang=a*2.**(-1.-u*(j%bits))*(-1 if half else 1)
                c,s=cos(ang),sin(ang)
                for w in cur:
                    if ((w[j]>>r)&3)!=2:
                        continue
                    alt=w[:j]+(w[j]^(3<<r),)+w[j+1:]
                    x,y=cur[w],cur[alt]
                    if mode=='deph':
                        cur[w],cur[alt]=(c*c*x+s*s*y,s*s*x+c*c*y)
                    else:
                        cur[w],cur[alt]=(c*x-s*y,s*x+c*y)
            k=half*2*(g-1)+step
            if masks is not None and k<len(masks) and masks[k]:
                for w in cur:
                    if (idx[w]&masks[k]).bit_count()%2:
                        cur[w]=-cur[w]
    if segment!='reverse':
        vertical(0)
    if segment=='both' and mode!='deph':
        for w in cur:
            E=sum((w[j]&w[k]).bit_count() for j,k in zip(sequence,sequence[1:]))
            cur[w]*=exp(1j*phi*E)
    if segment!='forward':
        vertical(1)
    state=[0.]*(1<<(g*m));out=[0.]*D
    for word,v in cur.items():
        h=idx[word];state[h]=v
        prob=(v if mode=='deph' else abs(v)**2)/g
        for r in range(g):
            out[(h>>(r*m))&(D-1)]+=prob
    return out,state


def logical(rows,bits,m,a=.65,u=0.,phi=pi,masks=None,merge=False):
    return propagate(rows,bits,m,a,u,phi,masks,merge)


def dephased(rows,bits,m,a=.65,u=0.,mode='deph'):
    args=dict(bits=bits,m=m,a=a,u=u)
    if mode=='deph':
        return propagate(rows,**args,mode='deph')[0]
    if mode!='mid':
        raise ValueError('Unknown channel')
    out=[0.]*(1<<m)
    inter=propagate(rows,**args,segment='forward')[1]
    for w,z in enumerate(inter):
        if not z:
            continue
        vals=[(w>>(r*m))&((1<<m)-1) for r in range(len(rows))]
        p=propagate(vals,**args,segment='reverse')[0]
        for y,v in enumerate(p):
            out[y]+=abs(z)**2*v
    return out


def validate(cfg,code):
    args={k:v for k,v in cfg.items() if k not in ('file','sha256')}
    rows,m=args['rows'],args['m'];g=len(rows);phase=args['phi']
    p,h,c=physical(code,m,g)
    q,psi=logical(**args)
    occ=totals(packed(rows,m),g,m)
    leakage=fsum(abs(v)**2 for k,v in enumerate(h) if v!=0 and totals(k,g,m)!=occ)
    R=4*m*(g-1)-2*m*int(args['merge'])
    L=g*(m-1)
    general=0 if phase in (0.,pi) else L
    counts=Counter(x=sum(x.bit_count() for x in rows),ry=2*R,cx=4*R+2*general,
                   cz=L if phase==pi else 0,u1=3*general,
                   z=sum(x.bit_count() for x in args['masks']))
    require(counts==c,'Incorrect gate counts at '+cfg['file'])
    proj=[fsum(p[y] for y in range(1<<m) if (y>>j)&1) for j in range(m)]
    diff=max(error(p,q),error(h,psi),leakage,abs(fsum(p)-1),error(proj,[v/g for v in occ]))
    require(diff<2.e-12,'Discrepancy at '+cfg['file'])
    if (not phase or not args['a'] or len(set(rows))==1) and not any(args['masks']):
        require(abs(abs(h[packed(rows,m)])-1)<2e-12,'Failed identity check')
    return dict(probabilities=p,counts=dict(c),leakage=leakage,max_error=diff)


def mean(rows):
    return [fsum(col)/len(rows) for col in zip(*rows)]


def tv(p,q):
    return .5*fsum(abs(x-y) for x,y in zip(p,q))


def witness(g=3,m=2,a=.65,phi=pi/2,left=0,right=3):
    """All binary mixtures of the left and right labels. The coefficient at degree g is a finite difference."""
    columns=[[] for _ in range(g+1)]
    for rows in product([left,right],repeat=g):
        columns[rows.count(right)].append(logical(rows,1,m,a,0.,phi)[0])
    sums=[[fsum(col) for col in zip(*arr)] for arr in columns]
    high=[fsum((-1)**(g-k)*sums[k][y] for k in range(g+1)) for y in range(1<<m)]
    w=dict(g=g,m=m,a=a,phi=phi,left=left,right=right,
           leading=high,maximum=max(map(abs,high)),half=[fsum(x)/(1<<g) for x in zip(*sums)])
    if g>=3 and (m,left,right)==(3,0,7):
        w['reduced']=reduce_degree(g,[mean(v) for v in columns],high)
    return w


def reduce_degree(g,unreduced,c):
    """Drop one degree while preserving each endpoint and pointwise normalization."""
    scale=2**(2*g-5)
    out=[unreduced[0]]
    for i in range(1,g):
        # Coefficient of t(t-1)T_(g-2)(2t-1) / scale in normalized degree-g Bernstein basis.
        correction=-(-1)**(g-1-i)*comb(2*g-4,2*i-2)/(comb(g,i)*scale)
        out.append([(g*(q-correction*k)-i*r)/(g-i) for q,k,r in zip(unreduced[i],c,out[-1])])
    require(error(out[-1],unreduced[-1])<1e-12,'Endpoint mismatch')
    out[-1]=unreduced[-1]
    # Protect exact deterministic endpoints against roundoff in the direct propagation.
    for row,idx in [(out[0],0),(out[-1],7)]:
        require(abs(row[idx]-1)<1e-12,'Endpoint changed')
        row[:]=[float(j==idx) for j in range(8)]
    for row in out:
        require(min(row)>=0 and abs(fsum(row)-1)<1e-12,'Degree reduction needs positive probabilities')
        row[:]=[u/fsum(row) for u in row]
    def evaluate(rows,t):
        n=len(rows)-1
        return [fsum(comb(n,i)*t**i*(1-t)**(n-i)*v for i,v in enumerate(col)) for col in zip(*rows)]
    minimum=min(min(row) for row in out[1:-1])
    require(minimum>0,'Interior probability vanished')
    def inner(rows,y):
        return sqrt(min(r[y] for r in rows[1:-1]))
    upper_H=sqrt(fsum((v/(inner(unreduced,j)+inner(out,j)))**2 for j,v in enumerate(c)))/(4*scale)
    upper_tv=fsum(map(abs,c))/(8*scale)
    grid_h=grid_tv=0.
    for i in range(1001):
        t=i/1000.
        x,y=evaluate(unreduced,t),evaluate(out,t)
        h=sqrt(.5*fsum((sqrt(l)-sqrt(r))**2 for l,r in zip(x,y)))
        grid_h=max(h,grid_h)
        grid_tv=max(tv(x,y),grid_tv)
    require(grid_h<=upper_H+1.e-12 and grid_tv<=upper_tv+1.e-12,'Excessive reduction error')
    return dict(bernstein=out,minimum_interior=minimum,upper_H=upper_H,upper_tv=upper_tv,grid_H=grid_h,grid_tv=grid_tv)


def onebody(rows,bits,m,a=.65,u=0.,mode='deph'):
    """All pooled cell probabilities from one-particle transport and independent columns."""
    g=len(rows); marg=[[0.]*m for _ in rows]
    links=list(range(g-1))+list(reversed(range(g-1)))
    for j in range(m):
        ang=.5*a*2.**(-u*(j%bits));c,s=cos(ang),sin(ang)
        H=[[float(r==i) for i in range(g)] for r in range(g)]
        for i in links:
            x,y=H[i],H[i+1]
            if mode=='mid':
                H[i]=[c*l+s*r for l,r in zip(x,y)]
                H[i+1]=[-s*l+c*r for l,r in zip(x,y)]
            else:
                H[i]=[c*c*l+s*s*r for l,r in zip(x,y)]
                H[i+1]=[s*s*l+c*c*r for l,r in zip(x,y)]
        if mode=='mid':
            H=[[v*v for v in row] for row in H]
        middle=[fsum(w*((x>>j)&1) for w,x in zip(row,rows)) for row in H]
        for r in range(g):
            marg[r][j]=fsum(H[i][r]*middle[i] for i in range(g))
    def probability(row,y):
        v=1.
        for j,t in enumerate(row):
            v*=t if (y>>j)&1 else 1.-t
        return v
    return [fsum(probability(row,y) for row in marg)/g for y in range(1<<m)]


def controls(g,m):
    result={}
    for mode in ['mid','deph']:
        data=[[] for _ in range(g+1)]
        for rows in product([0,(1<<m)-1],repeat=g):
            data[rows.count((1<<m)-1)].append(onebody(rows,1,m,mode=mode))
        sums=[[fsum(col) for col in zip(*arr)] for arr in data]
        high=[fsum((-1)**(g-k)*sums[k][y] for k in range(g+1)) for y in range(1<<m)]
        if g>m:
            require(max(map(abs,high))<2.e-12, 'Too high a dephased polynomial degree')
        result[mode]=dict(leading=high,maximum=max(map(abs,high)),half=[fsum(x)/(1<<g) for x in zip(*sums)])
    return result


def main(save=False):
    manifest=json.loads((HERE/'manifest.json').read_text())
    programs={}
    for cfg in manifest:
        name=cfg['file']
        require(name not in programs,'Repeated file name')
        code=(HERE/name).read_bytes()
        require(hashlib.sha256(code).hexdigest()==cfg['sha256'],'Broken hash '+name)
        programs[name]=validate(cfg,code.decode('ascii'))
    def get(tag):
        return programs[tag+'.qasm']['probabilities']
    for g in range(2,7):
        for tag in ('pi','half'):
            name=f'g{g}_{tag}_'
            require(error(get(name+'coherent'),get(name+'merged'))<2.e-12,'Bad merge')
    uni=mean([get('g3_'+''.join(map(str,rows))) for rows in product(range(4),repeat=3)])
    require(error(uni,[.25]*4)<2.e-12,'Uniform distribution moved')
    rows=[0,1,3]
    coh=get('g3_013');mid=dephased(rows,1,2,mode='mid');full=dephased(rows,1,2)
    avg=mean([logical(rows,1,2,phi=pi/2,masks=[0,0,0,j,0,0,0])[0] for j in range(64)])
    require(error(mid,avg)<2.e-12, 'Failed full midpoint average')
    sample=mean([logical([1,2],1,2,phi=pi/2,masks=seq)[0] for seq in product(range(16),repeat=3)])
    require(error(sample,dephased([1,2],1,2))<2.e-12, 'Failed all-mask average')
    onebody_err=0.;num=0
    for group,bits,m in [([0,1,3],1,2),([2,1,6,5],1,3),([3,8,14],2,4),([0,3,1,0,2,3],1,2)]:
        for mode in ('mid','deph'):
            p=dephased(group,bits,m,.72,.5,mode)
            q=onebody(group,bits,m,.72,.5,mode)
            onebody_err=max(onebody_err,error(p,q));num+=1
    require(onebody_err<2e-12,'One-particle kernel failed')
    tests=[]
    for g in range(2,7):
        w=witness(g=g,m=3,right=7)
        w.update(controls(g,3))
        require(w['maximum']>.01,'Weak or missing high-degree term')
        tests.append(w)
    sample_witness=dict(rows=rows,coherent=coh,mid=mid,full=full,
                        tv_mid=tv(coh,mid),tv_full=tv(coh,full),mid_mask_error=error(mid,avg),
                        full_mask_error=error(sample,dephased([1,2],1,2)),onebody_error=onebody_err,
                        checked_onebody=num,uniform=uni)
    data=dict(programs=programs,checks=sample_witness,degree=tests)
    path=HERE/'verified.json'
    if save:
        path.write_text(json.dumps(data,indent=1)+'\n')
    else:
        ref=json.loads(path.read_text())
        require(programs.keys()==ref['programs'].keys(),'Program names changed')
        for name,r in programs.items():
            b=ref['programs'][name]
            require(error(r['probabilities'],b['probabilities'])<2.e-12,'Changed output')
            require(r['counts']==b['counts'],'Changed gate count')
        for r,b in zip(tests,ref['degree']):
            require(error(r['leading'],b['leading'])<2.e-12,'Degree witness changed')
    print(len(manifest),'programs verified. Maximum error',max(r['max_error'] for r in programs.values()),
          'maximum leakage',max(r['leakage'] for r in programs.values()))
    print('Control checks',sample_witness)
    for w in tests:
        print('Group',w['g'],'max absolute highest coefficient, coherent, mid, full',
              w['maximum'],w['mid']['maximum'],w['deph']['maximum'])
        if 'reduced' in w:print('Positive degree reduction', {k:v for k,v in w['reduced'].items() if k!='bernstein'})


if __name__=='__main__':
    main('--save' in sys.argv)
