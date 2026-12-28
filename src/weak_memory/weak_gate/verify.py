"""Primitive QASM replay, independent exchange and pair amplitudes, charge diagnostics."""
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


def logical(theta,g,d,e,L=2,masks=None,reverse=False):
    """Independent gate matrices with a coherent untouched A register."""
    m=len(theta)//2;N=1<<m
    masks=[0]*L if masks is None else masks
    z=[interleave(x) for x in range(N)]
    init=[(cos(pi/4-t/2),sin(pi/4-t/2)) for t in theta]
    A=[prod(init[2*j][a>>j&1] for j in range(m)) for a in range(N)]
    B=[prod(init[2*j+1][b>>j&1] for j in range(m)) for b in range(N)]
    v=[0j]*(N*N)
    for a in range(N):
        w=[A[a]*B[b^a] for b in range(N)]
        plus,minus=exp(.5j*d),exp(-.5j*d)
        for t in (reversed(range(L)) if reverse else range(L)):
            if masks[t]:
                w=[x*(-1)**((b&int(masks[t])).bit_count()) for b,x in enumerate(w)]
            for k in range(m-1):
                if (t+k)%2:continue
                h=1<<k
                for u in range(N):
                    if u&(3*h):continue
                    a0,a1,b0,b1=u,u+h,u+2*h,u+3*h
                    x,y=w[a0],w[b1]
                    w[a0]=minus*(cos(e)*x-sin(e)*y)
                    w[b1]=minus*(sin(e)*x+cos(e)*y)
                    x,y=w[a1],w[b0]
                    w[a1]=plus*(cos(g)*x-1j*sin(g)*y)
                    w[b0]=plus*(cos(g)*y-1j*sin(g)*x)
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

def classical_step(v,m,g,e,t):
    v=list(v)
    for k in range(t%2,m-1,2):
        f=(1<<(2*k+1))|(1<<(2*k+3))
        for j,x in enumerate(v):
            if j&(1<<(2*k+1)):continue
            y=v[j^f];w=sin(g if (j&f) else e)**2
            v[j]=x+w*(y-x);v[j^f]=y+w*(x-y)
    return v

def dephasing(compiler):
    cfg=dict(theta=[.73,-.62,1.01,.53,-1.09,.25],g=.77,d=.39,e=.106,L=3)
    m=3;target=law(logical(**cfg));rows={}
    for name,first in [('full',0),('gaps',1)]:
        p=law(logical(**dict(cfg,L=first)))
        for t in range(first,cfg['L']):p=classical_step(p,m,cfg['g'],cfg['e'],t)
        q=[0.]*len(p);N=0
        for tail in product(range(1<<m),repeat=cfg['L']-first):
            code=compiler(**cfg,masks=[0]*first+list(tail))
            for i,v in enumerate(physical(code)):q[i]+=abs(v)**2
            N+=1
        q=[r/N for r in q]
        rows[name]=dict(mask_paths=N,error=err(p,q),terminal_TV=tv(q,target),
                       B_TV=tv(coarse(q,m),coarse(target,m)))
        need(err(p,q)<1.e-12,'Mask propagation')
    return rows

def witness(cfg):
    gamma=cfg['e'];L=cfg['L'];m=len(cfg['theta'])//2
    v=logical(**cfg);p=coarse(law(v),m)
    rev=coarse(law(logical(**cfg,reverse=True)),m)
    p0=coarse(law(logical(**dict(cfg,L=0))),m)
    fixed=coarse(law(logical(**dict(cfg,e=0.))),m)
    drift=charge(p,m)-charge(p0,m)
    result=dict(before=charge(p0,m),after=charge(p,m),mean_shift=drift,
                drift_bound=4*(sum(len(range(t%2,m-1,2)) for t in range(L)))*abs(sin(gamma))/m,
                source_vs_exact_B_TV=tv(p,fixed),reverse_B_TV=tv(p,rev),purity_first_mode=purity(v),
                initial_purity=purity(logical(**dict(cfg,L=0))),fixed_count_error=err(counts(fixed,m),counts(p0,m)))
    need(result['purity_first_mode']<.99999 and result['reverse_B_TV']>.001 and abs(drift)>.001,'Witness is inactive')
    return result

def check():
    compiler=runpy.run_path(str(HERE/'build.py'))['circuit']
    manifest=json.loads((HERE/'manifest.json').read_text())
    largest=norm=chargeerr=parityerr=firsterr=0.;details=[];hist=[]
    for r in manifest:
        path=HERE/r['file'];data=path.read_bytes();cfg=r['cfg'];src=data.decode('ascii')
        need(hashlib.sha256(data).hexdigest()==r['sha256'] and src==compiler(**cfg),'Fixture '+r['file'])
        actual=physical(src);ideal=logical(**cfg);e=err(actual,ideal);largest=max(largest,e)
        m=len(cfg['theta'])//2
        p=coarse(law(actual),m);norm=max(norm,abs(sum(p)-1))
        p0=coarse(law(logical(cfg['theta'],0.,0.,0.,0)),m)
        n=counts(p,m);n0=counts(p0,m);d=charge(p,m)-charge(p0,m)
        parityerr=max(parityerr,abs(sum(n[::2])-sum(n0[::2])))
        if not cfg['e']:chargeerr=max(chargeerr,err(n,n0))
        bound=(4*abs(sin(cfg['e']))/m)*sum((m-t%2)//2 for t in range(cfg['L']))
        need(abs(d)<=bound+1.e-12,'Drift exceeds bound')
        if cfg['L']==1:
            th=cfg['theta'];theta=cfg['e'];mask=(cfg.get('masks') or [0])[0]
            z=[sin(a)*sin(b) for a,b in zip(th[::2],th[1::2])]
            x=[cos(b)*(-1)**((mask>>j)&1) for j,b in enumerate(th[1::2])]
            expected=sum((cos(2*theta)-1)*(z[j]+z[j+1])-sin(2*theta)*x[j]*x[j+1]
                         for j in range(0,m-1,2))/m
            firsterr=max(firsterr,abs(d-expected))
        if r['file']=='witness.qasm':hist=witness(cfg)
        details.append(dict(file=r['file'],max_error=e,drift=d,bound=bound,
                            counts=dict(Counter(line.split('(')[0].split()[0] for line in src.splitlines()[4:]))))
    need(max(largest,norm,chargeerr,parityerr,firsterr)<1.e-11,'Verification mismatch')
    return dict(count=len(details),max_error=largest,norm_error=norm,fixed_count_error=chargeerr,
                global_parity_error=parityerr,one_round_formula_error=firsterr,witness=hist,
                masks=dephasing(compiler),details=details)

if __name__=='__main__':
    db=check()
    print({k:v for k,v in db.items() if k!='details'})
    p=HERE/'verified.json'
    if '--save' in sys.argv:p.write_text(json.dumps(db,indent=1)+'\n')
    else:
        ref=json.loads(p.read_text())
        need(ref['count']==db['count'],'Case count')
        for key in ref['witness']:need(abs(ref['witness'][key]-db['witness'][key])<1e-10,'Witness '+key)
        for a,b in zip(ref['details'],db['details'],strict=True):
            need(a['file']==b['file'] and a['counts']==b['counts'],'Resource mismatch')
