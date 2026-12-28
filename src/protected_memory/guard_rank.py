"""Classical simulation via a folded ordering, with independent sector rank stress tests."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
from math import gcd
from pathlib import Path
from functools import lru_cache
import time,sys,json

def preparation(theta):
    t=np.asarray(theta,float).reshape(-1,2)
    if len(t)%2!=1:raise ValueError('Use an odd number of modes')
    a=np.pi/4-.5*t
    c,s=np.cos(a),np.sin(a)
    # axes: mode, parity bit r, logical first bit q
    v=np.stack([np.stack([c[:,0]*c[:,1],s[:,0]*s[:,1]],1),
                np.stack([c[:,0]*s[:,1],s[:,0]*c[:,1]],1)],1)
    p=(v*v).sum(2)
    return p,v/np.sqrt(np.where(p>0,p,1.)[:,:,None])

def match(m,t):
    c=(pow(2,t,m)-1)%m
    return [((c+u)%m,(c-u)%m) for u in range(1,(m+1)//2)]

def rx(beta):
    a=np.cos(.5*beta);b=-1j*np.sin(.5*beta)
    return np.array([[a,b],[b,a]])
H=np.array([[1.,1.],[1.,-1.]])/np.sqrt(2)

@lru_cache(200)
def order(m,L):
    """Search modular relabelings for a low crossing bound, without looking at the state."""
    if m==1:return (0,),0
    c=np.array([(pow(2,t,m)-1)%m for t in range(L)],int)
    # d is twice the translation in the new coordinate, in units modulo m.
    best=None
    for mul in (range(1,m) if m<=33 else (1,)):
        if gcd(mul,m)!=1:continue
        delta=(mul*c[None,:]-np.arange(m)[:,None])%m
        costs=[]
        for i in [0,1]:
            z=(delta-i)%m
            costs.append(np.minimum(z,m-z).sum(1))
        mx=np.maximum(*costs)
        k=int(np.argmin(mx*(m*max(L,1)+1)+costs[0]+costs[1]))
        candidate=(int(mx[k]),int(costs[0][k]+costs[1][k]),mul,k)
        if best is None or candidate<best:best=candidate
    _,_,mul,k=best
    fold=[0]+[s*z for z in range(1,(m+1)//2) for s in (1,-1)]
    perm=tuple((pow(mul,-1,m)*(2*z+k))%m for z in fold)
    # Actual max includes clipping by prefix and complement size.
    sizes=np.arange(1,m)
    d=(mul*c[None,:]-k-(sizes[:,None]%2==0))%m
    cut=np.minimum(np.minimum(d,m-d),np.minimum(sizes,m-sizes)[:,None]).sum(1)
    return perm,int(cut.max())

@lru_cache(32)
def templates(m,L,beta,gamma):
    """The two output x two input tensor slices at each mode, after routing labels."""
    perm,maxcross=order(m,L)
    if maxcross>10:raise ValueError('Reference sampler caps log2 bond dimension at 10')
    idx=np.empty(m,int);idx[list(perm)]=np.arange(m)
    involved=[{} for _ in range(m)]
    for t in range(L):
        for a,b in match(m,t):
            l,r=sorted((int(idx[a]),int(idx[b])))
            e=(t,l,r)
            involved[l][t]=involved[r][t]=e
    gate=rx(beta);weights=np.array([np.cos(gamma/2),-1j*np.sin(gamma/2)])
    data=[];left=[];cache={}
    for i,inc in enumerate(involved):
        right=sorted(set(left).symmetric_difference(inc.values()))
        sig=tuple((left.index(e) if e in left else -1,right.index(e) if e in right else -1) if (e:=inc.get(t)) is not None else (-1,-1) for t in range(L))
        bypass=tuple((a,right.index(e)) for a,e in enumerate(left) if e in right)
        key=(len(left),len(right),sig,bypass)
        if key not in cache:
            a,b=np.indices((1<<len(left),1<<len(right)))
            T=np.broadcast_to(np.eye(2,dtype=complex),(*a.shape,2,2)).copy()
            for r,s in bypass:T[((a>>r)^(b>>s))&1==1]=0
            for r,s in sig:
                T=gate@T
                if r<0 and s<0:continue
                bits=(a>>r)&1 if r>=0 else (b>>s)&1
                T[:,:,1,:]*=(1.-2.*bits)[:,:,None]
                if s>=0:T*=weights[bits][:,:,None,None]
            cache[key]=(H@T).transpose(2,0,1,3).copy()
        data.append(cache[key]);left=right
    assert not left
    return perm,data

def mps(v,beta,gamma,L):
    perm,template=templates(len(v),L,beta,gamma)
    mats=[T@v[a] for a,T in zip(perm,template)]
    return perm,mats

def draw(v,beta,gamma,L,rng):
    perm,mats=mps(v,beta,gamma,L)
    # Right norm environments. No outcome is rejected.
    env=[None]*len(v);e=np.ones((1,1),complex)
    for i in range(len(v)-1,-1,-1):
        env[i]=e
        T=mats[i]
        e=((T@e)@T.conj().transpose(0,2,1)).sum(0)
        e/=np.max(abs(e))
    x=np.empty(len(v),np.int8);q=np.ones(1,complex)
    u=rng.random(len(v))
    for i,(a,T) in enumerate(zip(perm,mats)):
        z=q@T
        p=((z@env[i])*z.conj()).sum(1).real
        if p.sum()<=0 or p.min() < -1.e-10*p.sum():raise ArithmeticError('Check contraction precision')
        b=int(u[i]*p.sum()>=p[0]);x[a]=b
        q=z[b]/np.linalg.norm(z[b])
    return x

def sample(theta,beta,gamma,L,rng):
    """All measured bits, columns X then P. A single connected odd-width graph."""
    p,c=preparation(theta)
    r=(rng.random(len(c))<p[:,1]).astype(np.int8)
    v=c[np.arange(len(c)),r]
    return np.column_stack([draw(v,beta,gamma,L,rng),r])

def initial(v):
    y=np.ones(1,complex)
    for a,b in v:y=np.r_[a*y,b*y]
    return y

def rotate(y,j,U):
    z=y.reshape(-1,2,1<<j);a=z[:,0].copy();b=z[:,1].copy()
    z[:,0]=U[0,0]*a+U[0,1]*b;z[:,1]=U[1,0]*a+U[1,1]*b

def evolve(y,m,t,beta,gamma):
    gate=rx(beta)
    for j in range(m):rotate(y,j,gate)
    z=np.arange(len(y),dtype=np.int32)
    n=np.zeros(len(y),np.int16)
    for a,b in match(m,t):n+=((z>>a)^(z>>b))&1
    y*=np.exp(-.5j*gamma*((m//2)-2*np.arange(1+m//2)))[n]

def xx(y,m):
    return np.array([2*np.vdot(y.reshape(-1,2,1<<j)[:,0],y.reshape(-1,2,1<<j)[:,1]).real for j in range(m)])

def cut(y,perm,L):
    m=len(perm);side=set(perm[:m//2])
    inv=[m-1-i for i in perm]
    z=y.reshape((2,)*m).transpose(inv).reshape(1<<(m//2),-1)
    sv=np.linalg.svd(z,compute_uv=False)**2
    pairs=sum((a in side)!=(b in side) for t in range(L) for a,b in match(m,t))
    rank=int(np.searchsorted(sv.cumsum(),.999))+1
    return dict(cross=pairs,entropy=float(-sv@np.log2(np.maximum(sv,1.e-300))),r999=rank,
                discarded16=float(sv[16:].sum()),maxweight=float(sv[0]))

def check():
    rng=np.random.default_rng(427);worst=0.;entries=0
    for m in [1,3,5,7,9,11]:
        theta=np.arctan(rng.normal(size=(m,2)))
        p,c=preparation(theta)
        assert np.max(abs(p[:,0]-p[:,1]-np.sin(theta).prod(1)))<2.e-15
        r=(rng.random(m)<p[:,1]).astype(int);v=c[np.arange(m),r]
        y=initial(v)
        for t in range(4):
            beta,gamma=.717,1.23
            evolve(y,m,t,beta,gamma)
            z=y.copy()
            for j in range(m):rotate(z,j,H)
            perm,T=mps(v,beta,gamma,t+1)
            A=np.ones((1,1),complex)
            for h in T:A=np.concatenate([A@h[0],A@h[1]],axis=0)
            ids=np.arange(len(y));dest=sum(((ids>>j)&1)<<k for j,k in enumerate(perm))
            worst=max(worst,float(max(abs(z[dest]-A[:,0]))))
            entries+=len(y)
            assert sample(theta,beta,gamma,t+1,rng).shape==(m,2)
    assert worst<1.e-12
    return dict(amplitudes=entries,error=worst)

def study():
    rng=np.random.default_rng(62573)
    metrics=[]
    for m in [9,13,17,19]:
        theta=np.arctan(rng.normal(size=(m,2)))
        p,c=preparation(theta);r=(rng.random(m)<p[:,1]).astype(int);v=c[np.arange(m),r]
        for beta,gamma in [(.7,.55),(1.07,1.18)]:
            y=initial(v)
            x0=xx(y,m)
            for t in range(12):
                evolve(y,m,t,beta,gamma)
                L=t+1
                if L not in [1,2,3,4,6,8,12]:continue
                perm,mc=order(m,L);x=xx(y,m)
                d=dict(m=m,beta=beta,gamma=gamma,L=L,maxcross=mc,
                       rms=float(np.sqrt(np.mean(x*x))),change=float(np.sqrt(np.mean((x-x0)**2))),
                       natural=cut(y,list(range(m)),L),folded=cut(y,perm,L))
                metrics.append(d)
    return metrics

def speed():
    rng=np.random.default_rng(99354);rows=[]
    for m in [255,1023,4095]:
        theta=np.arctan(rng.normal(size=(m,2)))
        for L in [2,3]:
            times=[]
            for j in range(4):
                start=time.perf_counter()
                w=sample(theta,.7,.55,L,rng)
                times.append(1000*(time.perf_counter()-start))
            rows.append(dict(m=m,L=L,maxcross=order(m,L)[1],cold=times[0],median_ms=float(np.median(times[1:])),onebits=int(w.sum())))
    return rows

if __name__=='__main__':
    f=Path(__file__).with_suffix('.json')
    if '--read' in sys.argv:result=json.loads(f.read_text())
    elif '--check' in sys.argv:result=dict(check=check())
    else:
        result=dict(check=check(),ranks=study(),speed=speed())
        if '--save' in sys.argv:f.write_text(json.dumps(result,indent=1)+'\n')
        elif f.exists():
            for a,b in zip(result['ranks'],json.loads(f.read_text())['ranks'],strict=True):
                for k in ['natural','folded']:
                    assert a[k]['r999']==b[k]['r999'] and abs(a[k]['entropy']-b[k]['entropy'])<1.e-8
    print(result['check'])
    for a in result.get('ranks',[]):
        if a['m']==19:print(a['beta'],a['L'],a['natural']['r999'],a['folded']['r999'],round(a['folded']['entropy'],4),round(a['rms'],5))
    for a in result.get('speed',[]):print(a)
