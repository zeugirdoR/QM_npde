"""Protected parity and nonconstant Bell means on an open-ended matching schedule.
No enumeration of all protected sectors is needed. Site zero comes first."""
from functools import lru_cache
import numpy as np
from math import sin,cos,pi

@lru_cache(None)
def _channels(beta,gamma):
    I=np.eye(2)
    X=np.array([[0,1],[1,0]],complex)
    Y=np.array([[0,-1j],[1j,0]])
    Z=np.diag([1.,-1.])
    A=np.array([I,X,Y,Z]); B=np.array([np.kron(a,b) for a in A for b in A])
    U=cos(beta/2)*I-1j*sin(beta/2)*X
    V=(cos(gamma/2)*np.eye(4)-1j*sin(gamma/2)*np.kron(Z,Z))@np.kron(U,U)
    def chan(G,S):
        return np.einsum('aij,bji->ab',S,G@S@G.conj().T).real/len(G)
    T=chan(V,B).reshape(4,4,4,4)
    return chan(U,A),T[:,0,:,:],T

@lru_cache(None)
def _net(m,L,root):
    # Factor ids are mode coordinates at given time. Missing outputs mean a trace.
    live={root}; nodes=[]; ends=[]
    for t in reversed(range(L)):
        nxt=set();c=(2**t-1)%m
        for a in sorted(live):
            b=(2*c-a)%m
            if b in live and b<a:continue
            ids=[(t+1)*m+a]
            if a==b:
                ids.append(t*m+a); kind=0
            else:
                kind=1
                if b in live:ids.append((t+1)*m+b);kind=2
                ids.extend((t*m+a,t*m+b))
            nodes.append((kind,ids));nxt.update((a,b))
        live=nxt
    # Compute the whole output Bloch vector, leaving the root index open.
    ends=sorted(live)
    labs=[node[1] for node in nodes]+[[a] for a in ends]
    ids={i:l for i,l in enumerate(labs)}
    schedule=[];width=0
    while len(ids)>1:
        owner={};pairs=set()
        for i,w in ids.items():
            for x in w:
                if x in owner:pairs.add((owner[x],i))
                else:owner[x]=i
        def key(pair):
            i,j=pair;u,v=ids[i],ids[j];s=len(set(u)&set(v))
            return len(u)+len(v)-2*s,-s,max(len(u),len(v)),i,j
        i,j=min(pairs,key=key)
        u,v=ids.pop(i),ids.pop(j)
        shared=[x for x in u if x in v]
        idx=[x for x in u+v if x not in shared]
        width=max(width,len(idx))
        if width>10:raise ValueError("Reference contraction exceeds its live-index limit")
        schedule.append((i,j,([u.index(x) for x in shared],[v.index(x) for x in shared])))
        ids[len(labs)+len(schedule)-1]=idx
    return tuple(node[0] for node in nodes),ends,schedule,width

def _correct(src,weighted,beta,gamma,L,root):
    m=len(src);ops=_channels(beta,gamma)
    kinds,ends,plan,_=_net(m,L,root)
    ans=[]
    for ip in [False,True]:
        tensors=[ops[k] for k in kinds]+[(weighted if ip and a==root else src)[a] for a in ends]
        for i,j,axes in plan:tensors.append(np.tensordot(tensors[i],tensors[j],axes=axes))
        ans.append(tensors[-1][1])
    return ans

@lru_cache(None)
def collisions(m,L):
    roots=range(m) if 2**L>m else range(2**L-1)
    answer=[]
    for a in roots:
        active={a}
        for t in reversed(range(L)):
            c=(2**t-1)%m
            nb={(2*c-j)%m for j in active}
            if len(nb & active)>int(c in active):
                answer.append(a);break
            active|=nb
    return tuple(answer)

def moments(theta,beta,gamma,L,*,correct=True):
    """Return rows P, Q, PQ for an array of shape (m,2) or length 2m."""
    th=np.asarray(theta,float).reshape(-1,2);m=len(th)
    if m%2==0 or L<0:raise ValueError("Odd number of sites and nonnegative depth required")
    u,v=np.sin(th).T
    p=u*v;r=np.prod(np.cos(th),axis=1);zero=np.zeros(m)
    src=np.array([np.ones(m),r,zero,u]).T
    wt=np.array([p,zero,zero,v]).T
    X,Y,Z=[np.stack(a) for a in [(r,zero),(zero,zero),(u,v)]]
    cb,sb=cos(beta),sin(beta);cg,sg=cos(gamma),sin(gamma)
    for t in range(L):
        c=(2**t-1)%m
        Y,Z=cb*Y-sb*Z,sb*Y+cb*Z
        h=Z[0,(2*c-np.arange(m))%m]
        x0,y0=X[:,c].copy(),Y[:,c].copy()
        X,Y=cg*X-sg*Y*h,cg*Y+sg*X*h
        X[:,c]=x0;Y[:,c]=y0
    if correct:
        for a in collisions(m,L):X[:,a]=_correct(src,wt,float(beta),float(gamma),L,a)
    return np.vstack((p,X))

def _dense(theta,beta,gamma,L):
    """Pure state on 2m qubits with direct XX flips and diagonal ZZ phases."""
    theta=np.asarray(theta).reshape(-1,2);m=len(theta)
    i=np.arange(1<<(2*m));amp=np.ones(len(i),complex)
    for j,t in enumerate(theta.ravel()):
        a=pi/4-t/2
        amp*=np.where(i>>j&1,sin(a),cos(a))
    for t in range(L):
        for a in range(m):amp=cos(beta/2)*amp-1j*sin(beta/2)*amp[i^(3<<(2*a))]
        c=(2**t-1)%m
        for r in range(1,(m+1)//2):
            a,b=(c+r)%m,(c-r)%m
            amp*=np.exp(-.5j*gamma*(1-2*(((i>>(2*a))^(i>>(2*b)))&1)))
    v=[]
    for j in range(m):
        z=1-2*(((i>>(2*j))^(i>>(2*j+1)))&1)
        cross=(amp.conj()*amp[i^(3<<(2*j))]).real
        v.append([np.sum(z*abs(amp)**2),np.sum(cross),np.sum(z*cross)])
    return np.array(v).T

def _center(src,wt,beta,gamma,L,root):
    # x is the shifted root in 1..2^L-1. The only possible collision
    # layer is t = the exponent of two dividing x.
    m=len(src);x=root+1;t=(x&(-x)).bit_length()-1
    D=1<<(t+2);J=(1<<L)//D;C=(x//(1<<t)-1)//2
    assert J>=1 and 1<<L<=m
    one,half,whole=_channels(beta,gamma)
    def site(j,k):return ((x-D*j if k==0 else D*(j+1)-x)-1)%m
    def below(r,a,weighted):
        if r==0:return wt[a] if weighted and a==root else src[a]
        b=((1<<r)-2-a)%m
        if a==b:return one@below(r-1,a,weighted)
        return half.reshape(4,16)@np.kron(below(r-1,a,weighted),below(r-1,b,weighted))
    seq=sorted(range(J),key=lambda j:abs(2*j-C))
    peak=0;out=[]
    for weighted in [False,True]:
        # Accumulator has one index per dangling edge and one per pending tree node.
        acc=np.array(1.);live=[]
        def fuse(i,j,h):
            nonlocal acc,peak
            a,b=live.index(i),live.index(j)
            if (i[1] if h[1]==2 else i[0]%2)!=h[0]%2:a,b=b,a
            acc=np.tensordot(acc,half,axes=([a,b],[1,2]))
            for axis in sorted((a,b),reverse=True):live.pop(axis)
            live.append(h);peak=max(peak,len(live))
        for j in seq:
            for k in (0,1):
                if (j,k) in live:continue
                a=site(j,k);b=(D//2-2-a)%m;q=C-k-j
                u=below(t,a,weighted);live.append((j,k))
                if a==b:v=one@u
                else:
                    pair=np.kron(u,below(t,b,weighted))
                    if 0<=q<J:
                        assert b==site(q,k)
                        v=(whole.reshape(16,16)@pair).reshape(4,4);live.append((q,k))
                    else:v=half.reshape(4,16)@pair
                if len(live)>11:raise ValueError('Reference center contraction limited to 11 open indices')
                acc=np.multiply.outer(acc,v);peak=max(peak,len(live))
            h=(j,2);fuse((j,0),(j,1),h)
            while (h[0]^1,h[1]) in live:
                w=(h[0]^1,h[1]);parent=(h[0]//2,h[1]+1)
                fuse(h,w,parent);h=parent
        assert len(live)==1
        out.append(acc[1])
    return np.array(out),peak

def tree_moments(theta,beta,gamma,L,diagnostic=False):
    """Provable center-out contraction at 2**L <= m. Returns P,Q,PQ."""
    th=np.asarray(theta,float).reshape(-1,2);m=len(th)
    if 2**L>m:raise ValueError('Require 2**L <= m')
    u,v=np.sin(th).T;p=u*v;r=np.prod(np.cos(th),axis=1);zero=np.zeros(m)
    src=np.array([np.ones(m),r,zero,u]).T;wt=np.array([p,zero,zero,v]).T
    out=moments(th,beta,gamma,L,correct=False);peak=0
    for a in collisions(m,L):
        val,n=_center(src,wt,float(beta),float(gamma),L,a)
        peak=max(peak,n);out[1:,a]=val
    return (out,peak) if diagnostic else out

def checks():
    rng=np.random.default_rng(23341152);err=0.;n=0
    for m in [1,3,5,7,9]:
        theta=rng.uniform(-1.55,1.55,(m,2))
        for L in range(6):
            b,g=rng.uniform(-1.3,1.3,2)
            ref=_dense(theta,b,g,L)
            err=max(err,float(np.max(abs(ref-moments(theta,b,g,L)))))
            if 2**L<=m:err=max(err,float(np.max(abs(ref-tree_moments(theta,b,g,L)))))
            n+=ref.size
    assert err<1.e-12
    structure=0
    for L in range(2,9):
        m=2**L+1
        for x in range(1,2**L):
            active={x};v=(x&-x).bit_length()-1
            for t in reversed(range(L)):
                if t<L-1 and t>=v:
                    D=1<<(t+2);J=(1<<L)//D
                    symbols=[[(x-D*j)%m,(D*(j+1)-x)%m] for j in range(J)]
                    labels={a:(j,k) for j,pair in enumerate(symbols) for k,a in enumerate(pair)}
                    assert len(labels)==2*J and set(labels)==active
                    for a,(j,k) in labels.items():
                        b=(D//2-a)%m
                        if b in labels:
                            assert v==t and labels[b]==((x//(1<<t)-1)//2-k-j,k)
                new={(2**(t+1)-a)%m for a in active}
                if active&new:assert t==v
                active|=new
            structure+=1
    return dict(dense_values=n,dense_error=err,schedules=structure)

def benchmark():
    import time
    rng=np.random.default_rng(762013);x=rng.uniform(-1.5,1.5,(4095,2));runs=[]
    for L in range(1,7):
        a,b=.81,.64
        old=moments(x,a,b,L,correct=False)
        val=moments(x,a,b,L)
        y,peak=tree_moments(x,a,b,L,True)
        diff=float(np.max(abs(val-y)))
        assert diff<1.e-12
        samples=[]
        for i in range(3):
            t=time.perf_counter();tree_moments(x,a,b,L);samples.append(1000*(time.perf_counter()-t))
        runs.append(dict(L=L,affected=len(collisions(len(x),L)),live=peak,error=diff,
                independent_error=float(np.max(abs(val-old))),ms=float(np.median(samples))))
    return runs
if __name__=='__main__':
    from pathlib import Path
    import sys,json
    f=Path(__file__).with_suffix('.json')
    if '--read' in sys.argv:db=json.loads(f.read_text())
    else:
        db=dict(checks=checks(),runs=benchmark())
        if '--save' in sys.argv:f.write_text(json.dumps(db,indent=2)+'\n')
    print(json.dumps(db,indent=2))
