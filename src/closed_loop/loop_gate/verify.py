"""Check OpenQASM primitives against a separate calculation in the switch basis."""
import cmath
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import runpy
import sys

HERE=Path(__file__).resolve().parent


def require(ok,msg):
    if not ok:raise ValueError(msg)


def _cost(rows,b,d,s):
    """Compute the overlap from the two original values and their final destinations."""
    A=(1<<b)-1
    h=len(rows)//2
    winners=[]
    for k in range(d):
        word=0
        for i in range(h):
            v=h+(i+k)%h
            x,y=(rows[i]>>(b*k))&A,(rows[v]>>(b*k))&A
            if s>>(k*h+i)&1:x,y=y,x
            if x>y:word|=1<<i
            if y>x:word|=1<<v
        winners.append(word)
    cost=sum((x&y).bit_count() for x,y in zip(winners,winners[1:]))
    if d>=3:cost+=(winners[-1]&winners[0]).bit_count()
    return cost


def _angles(rows,b,d,a,u):
    A=(1<<b)-1
    h=len(rows)//2
    diff=[((rows[i]>>(b*k))&A)-((rows[h+(i+k)%h]>>(b*k))&A)
          for k in range(d) for i in range(h)]
    return [a*math.exp(-u*(v/A)**2) if v else 0. for v in diff]


def _turn(psi,angles,sign):
    for j,t in enumerate(angles):
        if not t:continue
        p,q=math.cos(t),sign*math.sin(t)
        for i in range(len(psi)):
            if i>>j&1:continue
            ix=i|(1<<j)
            x,y=psi[i],psi[ix]
            psi[i],psi[ix]=p*x-q*y,q*x+p*y


def logical(rows,b,d,a=.55,u=1.,phi=math.pi/2,L=1,masks=None):
    """Return all switch amplitudes, little-endian switch j = k*h+i."""
    angles=_angles(rows,b,d,a,u)
    N=1<<len(angles)
    if masks is None:masks=[0]*(2*L-1)
    require(len(masks)==2*L-1,'Mask count')
    phase=[cmath.exp(1j*phi*_cost(rows,b,d,s)) for s in range(N)]
    psi=[0j]*N
    psi[0]=1.
    for ell in range(L):
        sign=(-1)**ell
        _turn(psi,angles,sign)
        for s,p in enumerate(phase):psi[s]*=(-p if (s&masks[2*ell]).bit_count()%2 else p)
        _turn(psi,angles,-sign)
        if ell+1<L:
            for s in range(N):
                if (s&masks[2*ell+1]).bit_count()%2:psi[s]*=-1
    return psi


def physical(code):
    """Return the pure state before the complete terminal measurements."""
    lines=code.splitlines()
    n=int(re.fullmatch(r'qreg q\[(\d+)\];',lines[2]).group(1))
    require(lines[:4]==['OPENQASM 2.0;','include "qelib1.inc";',f'qreg q[{n}];',f'creg c[{n}];'],'Header')
    require(lines[-n:]==[f'measure q[{q}] -> c[{q}];' for q in range(n)],'Measurements')
    N=1<<n
    psi=[0j]*N
    psi[0]=1.
    for line in lines[4:-n]:
        two=re.fullmatch(r'(cx|cz) q\[(\d+)\],q\[(\d+)\];',line)
        if two:
            op,i,j=two.groups()
            i,j=int(i),int(j)
            require(max(i,j)<n and i!=j,'Control and target')
            v=1<<i
            u=1<<j
            if op=='cx':
                for t in range(0,N,2*u):
                    for w in range(t,t+u):
                        if v&w:psi[w],psi[w+u]=psi[w+u],psi[w]
            else:
                for t in range(u,N,2*u):
                    for w in range(t,t+u):
                        if v&w:psi[w]=-psi[w]
            continue
        one=re.fullmatch(r'(x|z|h|ry|u1)(?:\(([-+0-9.eE]+)\))? q\[(\d+)\];',line)
        require(one is not None,'Bad instruction '+line)
        op,x,j=one.groups()
        j=int(j)
        require(j<n and (x is not None)==(op in ('ry','u1')),'Primitive arguments')
        u=1<<j
        if op in ('u1','z'):
            p=-1 if op=='z' else cmath.exp(1j*float(x))
            for t in range(u,N,2*u):
                for w in range(t,t+u):psi[w]*=p
        else:
            if op=='x':a,b,c,d=0.,1.,1.,0.
            if op=='h':a=b=c=math.sqrt(.5);d=-a
            if op=='ry':a=d=math.cos(float(x)/2);c=math.sin(float(x)/2);b=-c
            for t in range(0,N,2*u):
                for w in range(t,t+u):
                    y,z=psi[w],psi[w+u]
                    psi[w],psi[w+u]=a*y+b*z,c*y+d*z
    return psi


def destinations(rows,b,d,s):
    h=len(rows)//2
    A=(1<<b)-1
    out=[]
    for r in range(2*h):
        v=0
        for k in range(d):
            i=r if r<h else (r-h-k)%h
            other=h+(i+k)%h if r<h else i
            source=other if s>>(k*h+i)&1 else r
            v|=rows[source]&(A<<(k*b))
        out.append(v)
    return out


def maxerr(a,b):
    require(len(a)==len(b),'Mismatched state lengths')
    return max(abs(x-y) for x,y in zip(a,b))


def margins(rows,b,d):
    return [sorted((v>>(b*j))&((1<<b)-1) for v in rows) for j in range(d)]


def product_control(rows,b,d,a,u,L,mode):
    """Population of each switch by complete dephasing or phase removal at each midpoint."""
    turns=_angles(rows,b,d,a,u)
    p=[]
    for t in turns:
        if mode=='deph':gain=math.cos(2*t)**(2*L)
        elif mode=='mid':gain=math.cos(2*t)**2*math.cos(4*t)**(L-1)
        else:raise ValueError('Expected mid or deph')
        p.append((1-gain)/2)
    return [math.prod(q if m>>i&1 else 1-q for i,q in enumerate(p)) for m in range(1<<len(p))]


def projector_control(rows,b,d,a,u,phi,L,mode):
    turns=_angles(rows,b,d,a,u)
    N=1<<len(turns)
    phases=[cmath.exp(1j*phi*_cost(rows,b,d,s)) for s in range(N)]
    p=[0.]*N
    def advance(psi,layer):
        ell=layer//2
        _turn(psi,turns,(-1)**(ell+layer%2))
        if layer%2==0:
            for i,v in enumerate(phases):psi[i]*=v
        if layer==2*L-1:
            for j,v in enumerate(psi):p[j]+=abs(v)**2
        elif mode=='deph' or mode==('mid' if layer%2==0 else 'cut'):
            for j,v in enumerate(psi):
                if v:
                    next_state=[0.]*N
                    next_state[j]=v
                    advance(next_state,layer+1)
        else:advance(psi,layer+1)
    advance([1.]+[0.]*(N-1),0)
    return p


def mask_checks():
    maximum=0.;total=0
    for rows,b,d,L in [([1,2],1,2,3),([2,5],1,3,2),([0,3,2,1],1,2,2)]:
        N=1<<(len(rows)//2*d)
        for mode in ['mid','cut','deph']:
            p0=projector_control(rows,b,d,.65,.16,1.39,L,mode)
            if mode!='cut':maximum=max(maximum,maxerr(p0,product_control(rows,b,d,.65,.16,L,mode)))
            slots=[range(N) if mode=='deph' or mode==('cut' if j%2 else 'mid') else [0]
                   for j in range(2*L-1)]
            p=[0.]*N
            count=math.prod(map(len,slots))
            for masks in itertools.product(*slots):
                psi=logical(rows,b,d,.65,.16,1.39,L,masks)
                for j,v in enumerate(psi):p[j]+=abs(v)**2/count
            total+=count
            maximum=max(maximum,maxerr(p,p0))
    require(maximum<2e-12,'Mask average or projector error')
    return dict(paths=total,worst=maximum)


def fixture_checks():
    decoder=runpy.run_path(str(HERE/"build.py"))["decode"]
    manifest=json.loads((HERE/'manifest.json').read_text())
    err=norm=leak=0.
    paths=0
    details=[]
    for r in manifest:
        opt=r.copy()
        fname=opt.pop('file')
        digest=opt.pop('sha256')
        code=(HERE/fname).read_bytes()
        require(hashlib.sha256(code).hexdigest()==digest,'Bad source '+fname)
        text=code.decode('ascii')
        physical_rows=opt.pop('physical_rows',False)
        actual=physical(text)
        base=logical(**opt)
        rows,b,d=opt['rows'],opt['b'],opt['d']
        n=len(rows)//2*d
        target=[0.]*len(actual) if physical_rows else base
        original=margins(rows,b,d)
        for s,v in enumerate(base):
            out=destinations(rows,b,d,s)
            require(margins(out,b,d)==original,'Marginal histogram changed')
            require(decoder(rows,b,d,s)==out,'Decoder mismatch')
            if physical_rows:
                ix=s+(sum(x<<(j*b*d) for j,x in enumerate(out))<<n)
                target[ix]=v
            paths+=1
        e=maxerr(actual,target)
        err=max(err,e)
        norm=max(norm,abs(math.fsum(abs(v)**2 for v in actual)-1))
        leak=max(leak,math.fsum(abs(v)**2 for v,t in zip(actual,target) if t==0))
        counter=Counter(s.split()[0].split('(')[0] for s in text.splitlines()[4:])
        details.append(dict(file=fname,error=e,counts=dict(counter)))
    require(max(err,norm,leak)<1.e-11,'Circuit discrepancy')
    return dict(count=len(manifest),marginal_checks=paths,max_error=err,max_norm=norm,max_leakage=leak,details=details)


def witness():
    rows=[0,63,21,42]
    b,d=2,3
    cfg=(rows,b,d,.62,.7,math.pi/2,2)
    compiler=runpy.run_path(str(HERE/"build.py"))["circuit"]
    psi=logical(*cfg)
    require(maxerr(physical(compiler(*cfg)),psi)<1.e-12,'Witness replay')
    def pool(p):
        q=[0.]*(1<<(b*d))
        for s,v in enumerate(p):
            for y in destinations(rows,b,d,s):q[y]+=v/len(rows)
        require(abs(sum(q)-1)<1.e-12,'Invalid pooled witness')
        return q
    q=pool([abs(x)**2 for x in psi])
    tv={}
    for mode in ('deph','mid','cut'):
        if mode=='cut':p=projector_control(*cfg,mode)
        else:p=product_control(rows,b,d,.62,.7,2,mode)
        r=pool(p)
        tv[mode]=sum(abs(x-y) for x,y in zip(q,r))/2
    require(min(tv.values())>.25,'No pooled interference witness')
    return tv


def run():
    totals=fixture_checks()
    totals['dephasing']=mask_checks()
    totals['witness_tv']=witness()
    return totals


if __name__=='__main__':
    result=run()
    path=HERE/'verified.json'
    if '--save' in sys.argv:path.write_text(json.dumps(result,indent=1)+'\n')
    else:
        ref=json.loads(path.read_text())
        require(result['count']==ref['count'] and result['marginal_checks']==ref['marginal_checks'],'Fixture count')
        for a,b in zip(result['details'],ref['details'],strict=True):
            require((a['file'],a['counts'])==(b['file'],b['counts']),'Source drift')
    print({k:v for k,v in result.items() if k!='details'})
