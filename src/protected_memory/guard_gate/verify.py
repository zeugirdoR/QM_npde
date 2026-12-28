"""Primitive QASM replay, conserved-sector evolution and independent control checks."""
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
        gate=re.fullmatch(r'(ry|rz|h|z)(?:\(([-+.0-9eE]+)\))? q\[(\d+)\];',line)
        need(gate is not None,'Unknown gate '+line)
        op,t,i=gate.groups();i=int(i)
        need(i<n and (t is not None)==(op in ('ry','rz')),'Invalid arguments')
        h=1<<i
        if op=='h':a=b=c=sqrt(.5);d=-a
        elif op=='ry':a=d=cos(float(t)/2);c=sin(float(t)/2);b=-c
        elif op=='rz':a=exp(-.5j*float(t));d=a.conjugate();b=c=0.
        else:a=1.;b=c=0.;d=-1.
        for offset in range(0,N,2*h):
            for x in range(offset,offset+h):
                u,w=v[x],v[x+h];v[x]=a*u+b*w;v[x+h]=c*u+d*w
    return v


def interleave(mask):
    return sum(1<<(2*i) for i in range(mask.bit_length()) if mask>>i&1)


def logical(theta,beta,gamma,L,masks=None,reverse=False,charges=None):
    """Condition on all pair parities, without normalization, then restore readout order."""
    m=len(theta)//2;N=1<<m
    inp=[(cos((pi/2-t)/2),sin((pi/2-t)/2)) for t in theta]
    w=[interleave(x) for x in range(N)]
    v=[0j]*(N*N)
    d=cos(beta/2);b=-1j*sin(beta/2)
    phases=[]
    for t in range(L):
        # Independent matching specification: pair all distinct modes reflected around c.
        F=(2**(t+1)-2)%m
        edges=[(a,h) for a in range(m) for h in range(a+1,m) if (a+h)%m==F]
        mask=0 if masks is None else masks[t]
        z=[exp(-.5j*gamma*sum((-1)**(((x>>a)^(x>>h))&1) for a,h in edges)) for x in range(N)]
        phases.append((z,[(-1)**(x&mask).bit_count() for x in range(N)]))
    for p in range(N):
        q=[prod(inp[2*j][x>>j&1]*inp[2*j+1][(x^p)>>j&1] for j in range(m)) for x in range(N)]
        for t,(z,mask) in enumerate(phases):
            if reverse:q=[u*f for u,f in zip(q,z)]
            for i in range(m):
                h=1<<i
                q=[d*u+b*q[x^h] for x,u in enumerate(q)]
            if not reverse:q=[u*f for u,f in zip(q,z)]
            f=exp(-.5j*sum(l*(-1)**(p>>i&1) for i,l in enumerate(charges[t]))) if charges else 1.
            q=[u*g*f for u,g in zip(q,mask)]
        for j in range(m):
            h=1<<j
            q=[(u*(-1 if x&h else 1)+q[x^h])/sqrt(2.) for x,u in enumerate(q)]
        for x,u in enumerate(q):v[w[x]|(w[p]<<1)]=u
    return v


def parity_table(theta):
    m=len(theta)//2
    p=[sin(theta[2*a])*sin(theta[2*a+1]) for a in range(m)]
    return [prod((1.+(-1)**(s>>a&1)*u)/2 for a,u in enumerate(p)) for s in range(1<<m)]


def parity_marginal(v):
    N=1<<((len(v).bit_length()-1)//2)
    w=[interleave(x) for x in range(N)]
    return [sum(abs(v[i|(j<<1)])**2 for i in w) for j in w]


def err(x,y):return max(abs(a-b) for a,b in zip(x,y,strict=True))
def tv(v,u):return sum(abs(abs(a)**2-abs(b)**2) for a,b in zip(v,u,strict=True))/2
def sign(v,j):return sum(abs(a)**2*(-1)**(x>>j&1) for x,a in enumerate(v))


def witness(cfg,compiler):
    m=len(cfg['theta'])//2
    v=physical(compiler(**cfg));r=logical(**cfg,reverse=True)
    z=logical(**dict(cfg,L=0))
    # Apply arbitrary parity phases at the close of every round.
    charges=[[.43*sin(.8*(a+1)*(t+1)) for a in range(m)] for t in range(cfg['L'])]
    ch=logical(**cfg,charges=charges)
    # Physical RZZ operations on the two sites of each mode just before decoding
    # are equivalent since they commute with both layers.
    source=compiler(**cfg).splitlines()
    extra=[]
    for a in range(m):
        i,j=2*a,2*a+1;phi=sum(c[a] for c in charges)
        extra.extend([f'cx q[{i}],q[{j}];',f'rz({phi}) q[{j}];',f'cx q[{i}],q[{j}];'])
    pos=len(source)-4*m
    qp=physical('\n'.join(source[:pos]+extra+source[pos:]))
    pur=sum(abs(sum(v[offset+i]*v[offset+j].conjugate() for offset in range(0,len(v),4)))**2 for i,j in product(range(4),repeat=2))
    xx=[sign(v,2*a) for a in range(m)]
    pp=[sign(v,2*a+1) for a in range(m)]
    bare=[sign(z,2*a) for a in range(m)]
    reverse=[sign(r,2*a) for a in range(m)]
    need(pur<.999 and tv(v,r)>1.e-6 and err(xx,reverse)>1.e-6 and err(xx,bare)>1.e-6,'Missing dynamics')
    need(tv(v,ch)<1.e-11 and err(qp,ch)<1.e-11,'Parity phase check')
    return dict(pair_purity=pur,xx=xx,parity=pp,xx_bare=bare,xx_reversed=reverse,
        reverse_TV=tv(v,r),max_xx_order_shift=err(xx,reverse),max_xx_bare_shift=err(xx,bare),
        parity_phase_TV=tv(v,ch),parity_phase_gate_error=err(qp,ch))


def dephasing(compiler):
    theta=[.97,-.68,1.23,.38,.81,.63];m=3;N=1<<m
    q=parity_table(theta);w=[interleave(i) for i in range(N)];worst=0.;count=0
    for L in [1,2]:
        prob=[0.]*(N*N)
        for masks in product(range(N),repeat=L):
            v=physical(compiler(theta,.79,-1.01,L,masks));count+=1
            for i,a in enumerate(v):prob[i]+=abs(a)**2/(N**L)
        for h,p in enumerate(q):
            for x in w:worst=max(worst,abs(prob[x|(w[h]<<1)]-p/N))
    need(worst<1.e-12,'Dephased terminal law')
    return dict(mask_schedules=count,error=worst)


def check():
    compiler=runpy.run_path(str(HERE/'build.py'))['circuit']
    manifest=json.loads((HERE/'manifest.json').read_text());details=[]
    mx=pm=norm=meanerr=0.
    for item in manifest:
        cfg=item['cfg'];name=item['file'];m=len(cfg['theta'])//2;L=cfg['L']
        code=(HERE/name).read_bytes()
        need(hashlib.sha256(code).hexdigest()==item['sha256'] and code.decode('ascii')==compiler(**cfg),'Program mismatch '+name)
        v=physical(code.decode('ascii'));u=logical(**cfg)
        w=err(v,u);mx=max(mx,w)
        pm=max(pm,err(parity_table(cfg['theta']),parity_marginal(v)))
        norm=max(norm,abs(1.-sum(abs(x)**2 for x in v)))
        for a in range(m):
            meanerr=max(meanerr,abs(sign(v,2*a+1)-sin(cfg['theta'][2*a])*sin(cfg['theta'][2*a+1])))
        counts=Counter(line.split()[0].split('(')[0] for line in code.decode('ascii').splitlines()[4:])
        need(counts['cx']==m+2*L*(m*bool(cfg['beta'])+(m//2)*bool(cfg['gamma'])),'CX count')
        details.append(dict(file=name,counts=counts,max_error=w))
        if name=='witness.qasm':wit=witness(cfg,compiler)
    need(max(mx,pm,norm,meanerr)<1e-10,'Replay failure')
    return dict(count=len(details),max_error=mx,parity_error=pm,parity_mean_error=meanerr,
                norm_error=norm,witness=wit,dephased=dephasing(compiler),details=details)


if __name__=='__main__':
    db=check()
    print({k:v for k,v in db.items() if k!='details'})
    path=HERE/'verified.json'
    if '--save' in sys.argv:path.write_text(json.dumps(db,indent=1)+'\n')
    else:
        ref=json.loads(path.read_text())
        for key in ['pair_purity','reverse_TV','max_xx_order_shift','max_xx_bare_shift']:
            need(abs(ref['witness'][key]-db['witness'][key])<1e-10,'Witness '+key)
        for a,b in zip(ref['details'],db['details'],strict=True):
            need(a['file']==b['file'] and a['counts']==b['counts'],'Resource mismatch')
    fitted=json.loads((HERE/'fitted.json').read_text())
    compile_fit=runpy.run_path(str(HERE/'build.py'))['circuit']
    worst=0.
    for item in fitted:
        cfg=item['config']
        src=(HERE/item['file']).read_text()
        need(src==compile_fit(**cfg),'Fitted source mismatch')
        need(src.count('cx ')==item['cx'],'Fitted gate count')
        worst=max(worst,err(physical(src),logical(**cfg)))
    need(worst<1.e-11 and len(fitted)==30,'Fitted program mismatch')
    print('Fitted programs',len(fitted),'maximum error',worst)
