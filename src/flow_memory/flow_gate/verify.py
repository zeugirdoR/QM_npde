"""Verify primitive OpenQASM against independent charge-conserving propagation."""
from pathlib import Path
import sys, re, json, runpy, hashlib
from math import cos,sin,pi,sqrt,prod
from cmath import exp
from collections import Counter
from itertools import product
HERE=Path(__file__).resolve().parent


def need(x,msg):
    if not x:raise RuntimeError(msg)


def physical(source):
    """Interpret the compiler's gates, returning a little-endian premeasurement vector."""
    lines=source.splitlines()
    n=int(re.fullmatch(r'qreg q\[(\d+)\];',lines[2]).group(1))
    need(lines[:4]==['OPENQASM 2.0;','include "qelib1.inc";',f'qreg q[{n}];',f'creg c[{n}];'],'Unexpected header')
    need(lines[-n:]==[f'measure q[{i}] -> c[{i}];' for i in range(n)],'Measurement layout')
    need(n<=20,'Dense interpreter is limited to 20 wires')
    N=1<<n;v=[0j]*N;v[0]=1.
    for line in lines[4:-n]:
        cnot=re.fullmatch(r'cx q\[(\d+)\],q\[(\d+)\];',line)
        if cnot:
            i,j=map(int,cnot.groups());need(i!=j and i<n and j<n,'Control and target')
            a,b=1<<i,1<<j
            for x in range(N):
                if x&a and not x&b:v[x],v[x|b]=v[x|b],v[x]
            continue
        gate=re.fullmatch(r'(rx|ry|rz|h|z)(?:\(([-+.0-9eE]+)\))? q\[(\d+)\];',line)
        need(gate is not None,'Unknown gate '+line)
        op,t,i=gate.groups();i=int(i)
        need(i<n and (t is not None)==(op in ('rx','ry','rz')),'Invalid arguments')
        h=1<<i
        if op=='h':a=b=c=sqrt(.5);d=-a
        elif op=='rx':a=d=cos(float(t)/2);c=b=-1j*sin(float(t)/2)
        elif op=='ry':a=d=cos(float(t)/2);c=sin(float(t)/2);b=-c
        elif op=='rz':a=exp(-.5j*float(t));d=a.conjugate();b=c=0.
        else:a=1.;b=c=0.;d=-1.
        for offset in range(0,N,2*h):
            for x in range(offset,offset+h):
                u,w=v[x],v[x+h];v[x]=a*u+b*w;v[x+h]=c*u+d*w
    return v


def interleave(mask):
    return sum(1<<(2*i) for i in range(mask.bit_length()) if mask>>i&1)


def bonds(m,t,layout):
    """Enumerate offsets relative to each merging dyadic block."""
    q=1<<t
    if layout=='tree':offsets=(0,)
    elif layout=='butterfly':offsets=range(q)
    elif layout=='cascade':offsets=(0,q//2) if t%2 else (0,)
    else:raise ValueError('Layout')
    return [(i+a,i+a+q) for i in range(0,m,2*q) for a in offsets if i+a+q<m]


def logical(theta,phase,g,d,layout='tree',L=None,masks=None,reverse=False):
    """Independent charge-sector propagation including the coherent A register."""
    m=len(theta)//2;need(m<=10,'Dense joint replay is limited to 10 modes');N=1<<m
    if L is None:L=(m-1).bit_length()
    masks=[0]*L if masks is None else masks
    z=[interleave(x) for x in range(N)]
    init=[(cos(pi/4-t/2),sin(pi/4-t/2)) for t in theta]
    A=[prod(init[2*j][a>>j&1] for j in range(m)) for a in range(N)]
    B=[prod(init[2*j+1][b>>j&1] for j in range(m)) for b in range(N)]
    R=[exp(1j*sum(phase[j]*((b>>j&1)-.5) for j in range(m))) for b in range(N)]
    v=[0j]*(N*N);plus,minus=exp(.5j*d),exp(-.5j*d)
    for a in range(N):
        w=[A[a]*B[b^a]*R[b] for b in range(N)]
        for t in (reversed(range(L)) if reverse else range(L)):
            if masks[t]:
                w=[x*(-1)**((b&int(masks[t])).bit_count()) for b,x in enumerate(w)]
            for k,l in bonds(m,t,layout):
                h,r=1<<k,1<<l
                for u in range(N):
                    if u&(h|r):continue
                    w[u]*=minus;w[u+h+r]*=minus
                    x,y=w[u+h],w[u+r]
                    w[u+h]=plus*(cos(g)*x-1j*sin(g)*y)
                    w[u+r]=plus*(cos(g)*y-1j*sin(g)*x)
        for b,x in enumerate(w):v[z[a]|(z[b]<<1)]=x
    return v

def err(x,y):return max(abs(a-b) for a,b in zip(x,y,strict=True))
def tv(p,q):return sum(abs(a-b) for a,b in zip(p,q,strict=True))/2
def law(v):return [abs(x)**2 for x in v]

def coarse(p,m):
    q=[0.]*(1<<m)
    a=[interleave(i) for i in range(1<<m)]
    for j,w in enumerate(a):
        q[j]=sum(p[u+2*w] for u in a)
    return q

def counts(q,m):
    v=[0.]*(m+1)
    for b,p in enumerate(q):v[b.bit_count()]+=p
    return v

def charge(q,m):return sum(p*(1-2*b.bit_count()/m) for b,p in enumerate(q))
def purity(v):
    # Trace out modes 1,...,m-1. Mode 0 consists of both A and B.
    return sum(abs(sum(v[a+j]*v[b+j].conjugate() for j in range(0,len(v),4)))**2
               for a in range(4) for b in range(4))

def means(q,m):return [sum((1-2*(b>>i&1))*v for b,v in enumerate(q)) for i in range(m)]

def classical_step(v,m,g,t,layout='tree'):
    """Single dephased layer on the full probability vector with interleaved A and B."""
    v=list(v);a=sin(g)**2
    for i,j in bonds(m,t,layout):
        h,r=1<<(2*i+1),1<<(2*j+1)
        for k,x in enumerate(v):
            if k&h or not k&r:continue
            t2=k^h^r;y=v[t2];v[k]=x+a*(y-x);v[t2]=y+a*(x-y)
    return v

def dephasing(compiler):
    cfg=dict(theta=[.73,-.62,1.01,.53,-1.09,.25,.43,-1.12],phase=[1.31,.11,-.69,.21],g=.77,d=.39,L=2)
    m=4;rows={}
    for layout in ('tree','cascade','butterfly'):
        cfg['layout']=layout;target=law(logical(**cfg));stats={}
        for name,first in [('full',0),('gaps',1)]:
            p=law(logical(**dict(cfg,L=first)))
            for t in range(first,cfg['L']):p=classical_step(p,m,cfg['g'],t,layout)
            q=[0.]*len(p);N=0
            for tail in product(range(1<<m),repeat=cfg['L']-first):
                code=compiler(**cfg,masks=[0]*first+list(tail))
                for i,v in enumerate(physical(code)):q[i]+=abs(v)**2
                N+=1
            q=[r/N for r in q]
            stats[name]=dict(mask_paths=N,error=err(p,q),terminal_TV=tv(q,target),
                             B_TV=tv(coarse(q,m),coarse(target,m)))
            need(err(p,q)<1.e-12,'Mask propagation')
        rows[layout]=stats
    return rows

def witness(cfg):
    m=len(cfg['theta'])//2
    v=logical(**cfg);p=coarse(law(v),m)
    rev=coarse(law(logical(**cfg,reverse=True)),m)
    p0=coarse(law(logical(**dict(cfg,L=0))),m)
    flipped=coarse(law(logical(**dict(cfg,phase=[-x for x in cfg['phase']]))),m)
    zero=coarse(law(logical(**dict(cfg,phase=[0.]*m))),m)
    delta=[a-b for a,b in zip(means(p,m),means(p0,m),strict=True)]
    result=dict(before=charge(p0,m),after=charge(p,m),site_changes=delta,
                rms_change=sqrt(sum(x*x for x in delta)/m),sign_B_TV=tv(p,flipped),uniform_phase_B_TV=tv(p,zero),
                reverse_order_B_TV=tv(p,rev),purity_first_mode=purity(v),
                initial_purity=purity(logical(**dict(cfg,L=0))),fixed_count_error=err(counts(p,m),counts(p0,m)))
    need(result['purity_first_mode']<.99999 and result['reverse_order_B_TV']>.001 and result['sign_B_TV']>.001 and result['rms_change']>.001 and abs(sum(delta))<1e-12,'Witness is inactive')
    return result

def deep_check(compiler):
    """Keep one A word symbolically to exercise a four-layer 15-site cascade."""
    m=15;a=0b100110000101101
    theta=[1.13*cos(j*.78+.17) for j in range(2*m)]
    phase=[1.37*sin(t)**2 for t in theta[::2]]
    g,d=.32,.57;masks=[1717,1289,31,7043]
    source=compiler(theta,phase,g,d,'cascade',4,masks).splitlines()
    # Inspect every original preparation gate and replace CX-conditioned Ry vectors
    # with the corresponding single-qubit amplitudes for this diagnostic A word.
    bare=['OPENQASM 2.0;','include "qelib1.inc";',f'qreg q[{m}];',f'creg c[{m}];']
    for j in range(2*m):
        arg=re.fullmatch(r'ry\(([^)]+)\) q\[(\d+)\];',source[j+4])
        need(arg and int(arg[2])==j and abs(float(arg[1])-(pi/2-theta[j]))<1.e-15,'Preparation at 15 modes')
    for i in range(m):
        need(source[4+2*m+i]==f'cx q[{2*i}],q[{2*i+1}];','Record copy')
        u=pi/2-theta[2*i+1]
        if a&(1<<i):u=pi-u
        bare.append(f'ry({u}) q[{i}];')
    def compress(match):
        j=int(match[1]);need(j%2==1,'Record must be inert')
        return f'q[{j//2}]'
    for line in source[4+3*m:-2*m]:
        bare.append(re.sub(r'q\[(\d+)\]',compress,line))
    bare.extend(f'measure q[{i}] -> c[{i}];' for i in range(m))
    v=physical('\n'.join(bare))
    w=[1.+0j]
    for i in range(m):
        alpha=pi/4-theta[2*i+1]/2
        pair=[cos(alpha),sin(alpha)]
        if a&(1<<i):pair.reverse()
        w=[x*pair[j]*exp(1j*(j-.5)*phase[i]) for j in (0,1) for x in w]
    # Explicit schedule, independent of the index generators.
    edges=[[(0,1),(2,3),(4,5),(6,7),(8,9),(10,11),(12,13)],
           [(0,2),(1,3),(4,6),(5,7),(8,10),(9,11),(12,14)],
           [(0,4),(8,12)],[(0,8),(4,12)]]
    for t,group in enumerate(edges):
        w=[x*(-1)**((b&masks[t]).bit_count()) for b,x in enumerate(w)]
        for i,j in group:
            f=(1<<i)|(1<<j);before=w
            w=[exp(-.5j*d)*x if (b&f) in (0,f) else
               exp(.5j*d)*(cos(g)*x-1j*sin(g)*before[b^f]) for b,x in enumerate(before)]
    e=err(v,w);need(e<1.e-12,'Fifteen-site conditional charge amplitudes')
    return dict(m=m,record=a,edges=sum(map(len,edges)),amplitude_error=e)

def large_layouts():
    match=runpy.run_path(str(HERE/'build.py'))['matching']
    stats={}
    for layout in ['tree','cascade','butterfly']:
        m=4095;edges=[]
        for t in range(12):
            layer=match(m,t,layout)
            need(layer==bonds(m,t,layout),'Schedule mismatch')
            sites=[j for edge in layer for j in edge]
            need(len(sites)==len(set(sites)) and all(0<=i<m for i in sites),'Nonmatching layer')
            edges.append(len(layer))
        stats[layout]=dict(m=m,layers=edges,edges=sum(edges),cx=m+6*sum(edges))
    return stats

def check():
    compiler=runpy.run_path(str(HERE/'build.py'))['circuit']
    manifest=json.loads((HERE/'manifest.json').read_text())
    largest=norm=chargeerr=drifterr=firsterr=gaugeerr=0.;details=[];hist={}
    for r in manifest:
        path=HERE/r['file'];data=path.read_bytes();cfg=r['cfg'];src=data.decode('ascii')
        need(hashlib.sha256(data).hexdigest()==r['sha256'] and src==compiler(**cfg),'Fixture '+r['file'])
        actual=physical(src);ideal=logical(**cfg);e=err(actual,ideal);largest=max(largest,e)
        m=len(cfg['theta'])//2;L=cfg.get('L',(m-1).bit_length());layout=cfg.get('layout','tree')
        p=coarse(law(actual),m);norm=max(norm,abs(sum(p)-1))
        p0=coarse(law(logical(**dict(cfg,L=0,masks=None))),m)
        n=counts(p,m);n0=counts(p0,m);delta=charge(p,m)-charge(p0,m)
        chargeerr=max(chargeerr,err(n,n0));drifterr=max(drifterr,abs(delta))
        shift=logical(**dict(cfg,phase=[x+.271 for x in cfg['phase']]))
        gaugeerr=max(gaugeerr,err(law(shift),law(actual)))
        if L==1:
            th=cfg['theta'];phase=cfg['phase'];g=cfg['g'];mask=(cfg.get('masks') or [0])[0]
            z=[sin(a)*sin(b) for a,b in zip(th[::2],th[1::2])]
            x=[cos(b)*(-1)**((mask>>j)&1) for j,b in enumerate(th[1::2])]
            expected=z.copy()
            for i,j in bonds(m,0,layout):
                current=sin(g)**2*(z[j]-z[i])+.5*sin(2*g)*x[i]*x[j]*sin(phase[i]-phase[j])
                expected[i]+=current;expected[j]-=current
            firsterr=max(firsterr,err(means(p,m),expected))
        if r['file'].startswith('witness_'):hist[layout]=witness(cfg)
        gates=dict(Counter(line.split('(')[0].split()[0] for line in src.splitlines()[4:]))
        K=sum(len(bonds(m,t,layout)) for t in range(L))
        need(gates['cx']==m+K*(4*bool(cfg['g'])+2*bool(cfg['d'])),'Gate count')
        details.append(dict(file=r['file'],max_error=e,drift=delta,counts=gates))
    need(max(largest,norm,chargeerr,drifterr,firsterr,gaugeerr)<1.e-11,'Verification mismatch')
    return dict(count=len(details),max_error=largest,norm_error=norm,fixed_count_error=chargeerr,
                mean_drift=drifterr,one_round_formula_error=firsterr,global_phase_error=gaugeerr,
                witness=hist,masks=dephasing(compiler),deep=deep_check(compiler),schedules=large_layouts(),details=details)

if __name__=='__main__':
    db=check()
    print({k:v for k,v in db.items() if k!='details'})
    p=HERE/'verified.json'
    if '--save' in sys.argv:p.write_text(json.dumps(db,indent=1)+'\n')
    else:
        ref=json.loads(p.read_text())
        need(ref['count']==db['count'],'Case count')
        for layout in ref['witness']:
            for key,a in ref['witness'][layout].items():
                b=db['witness'][layout][key]
                need((err(a,b) if isinstance(a,list) else abs(a-b))<1e-10,'Witness '+key)
        for a,b in zip(ref['details'],db['details'],strict=True):
            need(a['file']==b['file'] and a['counts']==b['counts'],'Resource mismatch')
