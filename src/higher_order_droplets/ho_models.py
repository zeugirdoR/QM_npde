"""Higher-order response test. No fitted settings depend on a measured outcome."""
import numpy as np,ctypes as ct
from pathlib import Path
from functools import lru_cache
from itertools import product
import study,interleaved as il,memory as hm,twopop as tp,signed as sg
from roots import Grid
from interleaved import ptr
@lru_cache(None)
def lib():
    obj=ct.CDLL(str(Path(__file__).resolve().with_name('libho.so')))
    i,p=ct.c_int,ct.c_void_p
    obj.path.argtypes=[i]*3+[p]*7
    obj.jet.argtypes=[i]*3+[p]*3
    obj.haar.argtypes=[i]+[p]*4
    obj.localK.argtypes=[i]+[p]*4
    for f in [obj.path,obj.jet,obj.haar,obj.localK]:f.restype=None
    return obj
def inv(ops):return [(-k,-v) for k,v in ops[::-1]]
def echo(t):
    # All programs listed in chronological order, not multiplication order.
    P=[(1,t)];S=[(2,t)]
    W=inv(S)+inv(P)+S+P
    return inv(P)+inv(W)+P+W
SIGNS=list(product((-1,1),repeat=3))
def tri(t,s):return [(1,t*s[0]),(2,t*s[1]),(1,t*s[2])]
def run(C,path,prob=False):
    k=np.asarray([y[0] for y in path],np.int32)
    t=np.array([y[1] for y in path],np.float64)
    q=np.empty(C.D)
    lib().path(C.D,len(k),int(prob),k.ctypes.data,ptr(t),*map(ptr,(C.X.c,C.X.sn,C.x,C.scratch,q)))
    return tp.normalize(q)
def read(C,x):
    z=x.copy();q=np.empty(len(z))
    lib().haar(C.D,*map(ptr,(C.X.c,C.X.sn,z,q)))
    return z
def jet(x,second=0,two=False):
    p=np.empty_like(x);q=np.empty_like(x) if two else np.empty(1)
    lib().jet(len(x),second,int(two),*map(ptr,(x,p,q)))
    return (p,q) if two else p
@lru_cache(None)
def transition():
    def J(a,b,f=0):
        u=np.zeros((16,16))
        for k in range(16):
            if (k&b) and not k&a:
                h=k^a^b^f;u[h,k]=1.;u[k,h]=-1.
        return u
    A=J(1,2)+J(4,8);B=J(4,2,8)
    C=A@B-B@A;K=C@A-A@C
    ix=np.full((16,16),-1,np.int32);coef=np.zeros((16,16))
    for i in range(16):
        js=np.flatnonzero(K[i]);ix[i,:len(js)]=js^i;coef[i,:len(js)]=K[i,js]
    return ix,coef
def local(x):
    M,V=transition();z=np.empty_like(x)
    lib().localK(len(x),M.ctypes.data,*map(ptr,(V,x,z)))
    return z
def quartic(x,k):
    # S is ordered. Its second log coefficient contributes an extra bracket.
    L=lambda y:2*jet(y)+jet(y,1)
    def b2(y):
        by,by2=jet(y,1,True)
        return by2-.5*jet(by,1)
    ax=jet(x)
    return .5*(L(k)-local(L(x)))+2*jet(b2(ax))-b2(jet(ax))-jet(jet(b2(x)))
def row(x,y):return np.einsum('ij,ij->i',x,y)
def gram(x,y,z=None):
    if z is None:return np.stack([row(x,x),2*row(x,y),row(y,y)])
    return np.stack([row(x,x),2*row(x,y),row(y,y),2*row(x,z),2*row(y,z),row(z,z)])
def power(t,deg):
    t=np.asarray(t)
    return np.stack([t**i for i in ([0,3,6] if deg==3 else [0,3,6,4,7,8])],axis=-1)
def positive(q):
    q=np.maximum(q,0.)
    return q/q.sum(-1,keepdims=True)
def echo_poly(C,deg=4):
    k=local(C.x)
    return gram(read(C,C.x),read(C,k),read(C,quartic(C.x,k)) if deg==4 else None)
def tri_poly(C,deg=3):
    # Density coefficients on the measured basis. Every mixed term in the
    # three-angle projection uses at least one insertion per sweep.
    x=C.x;a,a2=jet(x,0,True);b,b2=jet(x,1,True)
    X=read(C,x);A=read(C,a);B=read(C,b)
    second=2*row(X,read(C,2*a2+b2))+2*row(A,A)+row(B,B)
    if deg==2:return np.stack([row(X,X),second])
    ba=jet(a,1)
    three=2*(row(X,read(C,jet(ba)))+row(A,read(C,jet(b)+ba))+row(B,read(C,jet(a))))
    return np.stack([row(X,X),second,three])
def tri_laws(C,t):
    pos=neg=0.
    for s in SIGNS:
        q=run(C,tri(t,s))
        if s[0]*s[1]*s[2]>0:pos=pos+q
        else:neg=neg+q
    return pos*.25,neg*.25
def tri_approx(poly,t,degree):
    return positive(poly[0]+t*t*poly[1]+(t**3*poly[2] if degree==3 else 0.))
def density(C,kind,p):
    t=p['echo'];s=p['tri']
    if kind=='off':return run(C,[])
    if kind=='echo':return run(C,echo(t))
    if kind=='random':return .5*(run(C,echo(t))+run(C,echo(-t)))
    if kind=='deph':return run(C,echo(t),True)
    if kind=='tri':
        return sum(run(C,tri(s,h)) for h in SIGNS if np.prod(h)>0)*.25
    if kind=='neutral':return sum(tri_laws(C,s))*.5
    if kind=='tri_deph':return run(C,tri(s,(1,1,1)),True)
    if kind in ('tri2','tri3'):return tri_approx(tri_poly(C,int(kind[-1])),s,int(kind[-1]))
    if kind in ('cubic','quartic','cubic_opt','quartic_opt'):
        deg=3 if kind.startswith('cubic') else 4
        return positive(power(p.get(kind,t) if kind.endswith('_opt') else t,deg)@echo_poly(C,deg))
    if kind=='random_opt':return .5*(run(C,echo(p[kind]))+run(C,echo(-p[kind])))
    if kind=='deph_opt':return run(C,echo(p[kind]),True)
    raise KeyError(kind)
def fit(X,bits,kind='echo',cfg=None,folds=8):
    X=np.asarray(X,float)
    if X.ndim!=2 or X.shape[1]<2 or bits<1 or len(X)<32 or folds not in [2,8] or not np.all((0<=X)&(X<1)):
        raise ValueError('Supply at least 32 independent unit-cube rows and use 2 or 8 folds')
    g=Grid(X.shape[1],bits)
    if g.m>12:raise ValueError('Explicit array limit is 12 address bits')
    if cfg is None:cfg=study.read('ho_policy.json')
    return g,np.mean([density(il.Joint(hm.history(v,il.P)),kind,cfg) for v in sg.split(g,X,folds=folds)],0)
