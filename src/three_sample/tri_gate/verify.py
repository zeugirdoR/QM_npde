"""Verify primitive OpenQASM against independent charge-conserving propagation."""
from pathlib import Path
import sys, re, json, runpy, hashlib
from math import cos,sin,sqrt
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


def bonds(m,t):
    """Independent nested-block schedule for level t."""
    q=1<<t
    return [(b+i,b+i+q) for b in range(0,m,2*q) for i in range(q) if b+i+q<m]

def logical(z,phase,g,d,sweeps=2,masks=None,reverse=False):
    """Direct 2-by-2 charge-block reference independent of the compiled primitives."""
    m=len(z);need(0<m<=20,'Dense replay is limited to 20 modes');N=1<<m
    D=(m-1).bit_length();L=sweeps*D
    masks=[0]*L if masks is None else masks
    need(len(masks)==L and len(phase)==m,'Input width')
    w=[1.+0j]
    for a,p in zip(z,phase):
        u=sqrt(max(0.,(1.+a)/2))*exp(-.5j*p)
        v=sqrt(max(0.,(1.-a)/2))*exp( .5j*p)
        w=[b*r for r in (u,v) for b in w]
    return propagate(w,m,g,d,sweeps,masks,reverse)

def propagate(w,m,g,d,sweeps,masks=None,reverse=False):
    D=(m-1).bit_length();L=sweeps*D;N=1<<m
    masks=[0]*L if masks is None else masks
    plus,minus=exp(.5j*d),exp(-.5j*d)
    c=plus*cos(g);s=-1j*plus*sin(g)
    for a in range(L):
        if masks[a]:w=[x*(-1)**((b&int(masks[a])).bit_count()) for b,x in enumerate(w)]
        t=D-1-a%D if reverse else a%D
        for k,l in bonds(m,t):
            h,r=1<<k,1<<l
            for u in range(N):
                if u&(h|r):continue
                w[u]*=minus;w[u+h+r]*=minus
                x,y=w[u+h],w[u+r]
                w[u+h]=c*x+s*y
                w[u+r]=c*y+s*x
    return w

def err(x,y):return max(abs(a-b) for a,b in zip(x,y,strict=True))
def tv(p,q):return sum(abs(a-b) for a,b in zip(p,q,strict=True))/2
def law(v):return [abs(x)**2 for x in v]
def counts(q,m):
    v=[0.]*(m+1)
    for b,p in enumerate(q):v[b.bit_count()]+=p
    return v
def charge(q,m):return sum(p*(1-2*b.bit_count()/m) for b,p in enumerate(q))
def means(q,m):return [sum((1-2*(b>>i&1))*v for b,v in enumerate(q)) for i in range(m)]
def purity(v):
    return sum(abs(sum(v[j+a]*v[j+b].conjugate() for j in range(0,len(v),2)))**2
               for a in (0,1) for b in (0,1))

def classical_step(v,m,g,t):
    """Unequal terminal populations exchange with probability sin(g)^2."""
    v=list(v);a=sin(g)**2
    for i,j in bonds(m,t):
        h,r=1<<i,1<<j
        for k,x in enumerate(v):
            if k&h or not k&r:continue
            t2=k^h^r;y=v[t2];v[k]=x+a*(y-x);v[t2]=y+a*(x-y)
    return v

def boundary_step(v,m,g,d):
    """Evolve diagonal input by a whole sweep, then retain its diagonal."""
    q=[0.]*(1<<m)
    for b,p in enumerate(v):
        basis=[0j]*len(v);basis[b]=1.+0j
        w=law(propagate(basis,m,g,d,1))
        for j,u in enumerate(w):q[j]+=p*u
    return q
def dephasing(compiler):
    rows={}
    for m,sweeps,mode in [(3,2,'full'),(3,2,'cut'),(4,3,'boundary')]:
        cfg=dict(z=[.03,-.21,.86,.61][:m],phase=[1.31,.11,-.69,.21][:m],g=.73,d=.74,sweeps=sweeps)
        D=(m-1).bit_length();L=D*sweeps
        if mode=='full':
            active=list(range(L));target=law(logical(**dict(cfg,sweeps=0)))
            for a in range(L):target=classical_step(target,m,cfg['g'],a%D)
        elif mode=='cut':
            active=list(range(D,L));target=law(logical(**dict(cfg,sweeps=1)))
            for a in active:target=classical_step(target,m,cfg['g'],a%D)
        else:
            active=list(range(D,L,D))
            target=law(logical(**dict(cfg,sweeps=1)));p0=target
            for _ in range(1,sweeps):target=boundary_step(target,m,cfg['g'],cfg['d'])
            for a in range(D,L):p0=classical_step(p0,m,cfg['g'],a%D)
        mixture=[0.]*(1<<m);N=0
        for sched in product(range(1<<m),repeat=len(active)):
            masks=[0]*L
            for a,b in zip(active,sched):masks[a]=b
            code=compiler(**cfg,masks=masks)
            for j,x in enumerate(physical(code)):mixture[j]+=abs(x)**2
            N+=1
        mixture=[u/N for u in mixture]
        stats=dict(width=m,sweeps=sweeps,mask_paths=N,error=err(target,mixture),TV_vs_coh=tv(mixture,law(logical(**cfg))))
        need(stats['error']<1.e-12,'Mask schedule')
        if mode=='boundary':
            stats['TV_vs_swaps_after_first_sweep']=tv(target,p0)
            stats['site_mean_error_vs_swaps_after_first_sweep']=err(means(target,m),means(p0,m))
            need(stats['site_mean_error_vs_swaps_after_first_sweep']<1.e-12 and stats['TV_vs_swaps_after_first_sweep']>.00001,'Boundary correlations')
        rows[mode]=stats
    return rows

def witness(cfg):
    m=len(cfg['z']);v=logical(**cfg);p=law(v)
    rev=law(logical(**cfg,reverse=True))
    p0=law(logical(**dict(cfg,sweeps=0)))
    flipped=law(logical(**dict(cfg,phase=[-x for x in cfg['phase']])))
    zero=law(logical(**dict(cfg,phase=[0.]*m)))
    delta=[a-b for a,b in zip(means(p,m),means(p0,m),strict=True)]
    result=dict(before=charge(p0,m),after=charge(p,m),site_changes=delta,
                rms_change=sqrt(sum(x*x for x in delta)/m),phase_reversal_TV=tv(p,flipped),flat_phase_TV=tv(p,zero),
                reverse_order_TV=tv(p,rev),purity_first_mode=purity(v),initial_purity=purity(logical(**dict(cfg,sweeps=0))),
                fixed_count_error=err(counts(p,m),counts(p0,m)))
    need(result['purity_first_mode']<.99999 and result['reverse_order_TV']>.001 and result['phase_reversal_TV']>.001 and result['rms_change']>.001 and abs(sum(delta))<1.e-12,'Witness is inactive')
    return result

def check():
    api=runpy.run_path(str(HERE/'build.py'));compiler=api['circuit']
    manifest=json.loads((HERE/'manifest.json').read_text())
    largest=norm=chargeerr=drifterr=firsterr=gaugeerr=0.;details=[];hist={}
    for r in manifest:
        path=HERE/r['file'];data=path.read_bytes();cfg=r['cfg'];src=data.decode('ascii')
        need(hashlib.sha256(data).hexdigest()==r['sha256'],'Hash '+r['file'])
        code=compiler(**cfg)
        if src!=code:
            pat=r'\(([-+.0-9eE]+)\)'
            need(re.sub(pat,'()',src)==re.sub(pat,'()',code) and err(map(float,re.findall(pat,src)),map(float,re.findall(pat,code)))<1.e-14,'Regeneration')
        actual=physical(src);ideal=logical(**cfg);e=err(actual,ideal);largest=max(largest,e)
        m=len(cfg['z']);D=(m-1).bit_length();L=cfg.get('sweeps',2)*D
        p=law(actual);norm=max(norm,abs(sum(p)-1))
        p0=law(logical(**dict(cfg,sweeps=0,masks=None)))
        n=counts(p,m);n0=counts(p0,m);delta=charge(p,m)-charge(p0,m)
        chargeerr=max(chargeerr,err(n,n0));drifterr=max(drifterr,abs(delta))
        shift=logical(**dict(cfg,phase=[x+.271 for x in cfg['phase']]))
        gaugeerr=max(gaugeerr,err(law(shift),law(actual)))
        if L==1:
            z=cfg['z'];phase=cfg['phase'];g=cfg['g'];mask=(cfg.get('masks') or [0])[0]
            x=[sqrt(1.-v*v)*(-1)**((mask>>j)&1) for j,v in enumerate(z)]
            expected=z.copy()
            for i,j in bonds(m,0):
                current=sin(g)**2*(z[j]-z[i])+.5*sin(2*g)*x[i]*x[j]*sin(phase[i]-phase[j])
                expected[i]+=current;expected[j]-=current
            firsterr=max(firsterr,err(means(p,m),expected))
        if r['file']=='witness.qasm':hist=witness(cfg)
        gates=Counter(line.split('(')[0].split()[0] for line in src.splitlines()[4:])
        K=sum(len(bonds(m,t%D)) for t in range(L))
        need(gates['cx']==K*(4*bool(cfg['g'])+2*bool(cfg['d'])) and gates['ry']==m and gates['measure']==m,'Gate count')
        details.append(dict(file=r['file'],max_error=e,drift=delta,counts=dict(gates)))
    need(max(largest,norm,chargeerr,drifterr,firsterr,gaugeerr)<1.e-11,'Verification mismatch')
    widths={}
    for m in (3,4,7,8,15,16,31,255,4095):
        D=(m-1).bit_length();schedule=[bonds(m,t) for t in range(D)]
        need(all(pairs==api['matching'](m,t) for t,pairs in enumerate(schedule)),'Large schedule')
        k=sum(map(len,schedule))
        widths[str(m)]=dict(layer_sizes=list(map(len,schedule)),edges_per_sweep=k,cx_per_sweep=6*k)
    return dict(count=len(details),max_error=largest,norm_error=norm,fixed_count_error=chargeerr,
                mean_drift=drifterr,one_round_formula_error=firsterr,global_phase_error=gaugeerr,
                witness=hist,masks=dephasing(compiler),schedules=widths,details=details)

if __name__=='__main__':
    db=check()
    print({k:v for k,v in db.items() if k not in ('details','schedules')})
    p=HERE/'verified.json'
    if '--save' in sys.argv:p.write_text(json.dumps(db,indent=1)+'\n')
    else:
        ref=json.loads(p.read_text())
        need(ref['count']==db['count'] and ref['schedules']==db['schedules'],'Case count and gate counts')
        for key,a in ref['witness'].items():
            b=db['witness'][key]
            need((err(a,b) if isinstance(a,list) else abs(a-b))<1e-10,'Witness '+key)
        for a,b in zip(ref['details'],db['details'],strict=True):
            need(a['file']==b['file'] and a['counts']==b['counts'],'Resource mismatch')
