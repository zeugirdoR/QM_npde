"""Growing-order Droplets and exact classical counterparts. No true model is used here."""
from functools import lru_cache
import numpy as np
import model,turns
from roots import Grid,fwht
def order(d):return max(2,(2*d+2)//3)
@lru_cache(24)
def modes(g):
    z=np.arange(g.M);low=np.zeros(g.M,int);w=np.zeros(g.M,np.uint8)
    for j in range(g.d):low+=((z>>(j*g.bits))&(g.B-1))!=0
    for j in range(g.m):w^=((z>>j)&1).astype(np.uint8)
    return low,1.-2.*w
def character(g,mask):return modes(g)[1][np.arange(g.M)&mask]
def discover(g,ids,mode='chain'):
    low,_=modes(g)
    r=order(g.d)
    if mode=='chain':allowed=(low==r)
    elif mode=='any':allowed=low>0
    elif isinstance(mode,int):allowed=(low>0)&(low<=mode)
    else:raise KeyError(mode)
    spectrum=fwht(np.bincount(ids,minlength=g.M))
    return int(np.argmax(np.where(allowed,np.abs(spectrum),-1)))
def signs(g,ids,mask):
    return modes(g)[1][ids&mask]
def score(g,ids,mask):
    return float(signs(g,ids,mask).mean())
def exchange(z,angles,visibility=1.):
    """Exact forward calculation of the terminal X expectation on a batch of rows.
    Each step only retains the amplitude capable of reaching the last site.
    """
    a=np.ones(len(z))
    for i,t in enumerate(angles):a*=z[:,i]*(visibility*np.sin(t))
    return float(a.mean())
def local(g,ids,mask):
    active=[]
    for j in range(g.d):
        sub=mask&((g.B-1)<<(g.bits*j))
        if sub:active.append(signs(g,ids,sub))
    if not active:raise ValueError('The feature must be nonconstant')
    return np.stack(active,axis=1)
def stratify(p,char):
    if p is None:return np.full(len(char),1/len(char))
    u=p.copy()
    for s in [-1,1]:
        k=char==s;mass=p[k].sum()
        u[k]=.5*p[k]/mass if mass>1.e-14 else 1./len(char)
    return u
def pilot(g,X):
    return model.pilot(g,X)[1]
def spectral(g,X):
    return turns.Features(g,turns.source(g,X)).build(1.).shrink(.35,.1)
def law(u,c,b):
    q=u*(1+b*c)
    if np.min(q)<-1.e-13 or abs(q.sum()-1)>1.e-10:raise ValueError('Not a valid law')
    return np.maximum(q,0.)
def infer(g,X,kind='chain',conditional=True,t=np.pi/2,visibility=1.,shots=None,rng=None):
    """Use a validated conditional pilot or uniform within-sign probabilities.
    'direct' is the matched classical model. 'any' searches all supports.
    Integers specify maximum variable support for the one-mode model.
    """
    if not 0<=visibility<=1:raise ValueError('Use visibility in [0,1]')
    if kind=='pilot':return pilot(g,X)
    if kind=='spectral':return spectral(g,X)
    if kind=='uniform':return np.full(g.M,1./g.M)
    ids=g.labels(X);mid=len(X)//2
    mode=kind if isinstance(kind,int) or kind=='any' else 'chain'
    mask=discover(g,ids[:mid],mode)
    c=character(g,mask)
    u=stratify(pilot(g,X) if conditional else None,c)
    if kind=='chain':
        z=local(g,ids[mid:],mask)
        a=exchange(z,np.full(z.shape[1],t),visibility)
    elif kind=='dephased':a=0.
    elif kind=='direct' or mode!='chain':
        r=int(modes(g)[0][mask])
        a=score(g,ids[mid:],mask)*(visibility*np.sin(t))**r
    else:raise KeyError(kind)
    if shots is not None:
        if not isinstance(shots,int) or shots<1:raise ValueError('Use a positive shot count')
        a=2.*(rng if rng is not None else np.random.default_rng()).binomial(shots,np.clip((1+a)/2,0.,1.))/shots-1.
    return law(u,c,a)
def fit(X,bits=1,**kwargs):
    X=np.asarray(X,float)
    if X.ndim!=2 or X.shape[1]<2 or len(X)<8 or not np.all((X>=0)&(X<1)) or not isinstance(bits,int) or bits<1:
        raise ValueError('Provide at least eight independent unit-cube rows and a positive integer bits.')
    g=Grid(X.shape[1],bits)
    if g.m>18:raise ValueError('This explicit-grid implementation is limited to 18 address bits.')
    return g,infer(g,X,**kwargs)
