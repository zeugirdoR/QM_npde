"""Three independent writes, conservative repeated butterfly gates, and a fixed gain budget."""
from dataclasses import dataclass,replace,asdict
from pathlib import Path
from functools import lru_cache
import ctypes as ct, numpy as np,json
from scipy.stats import binom
from roots import Grid,fwht
from turns import walsh
import model
HERE=Path(__file__).resolve().parent
SAMPLED=['coh','deph','cut','bare']
@dataclass(frozen=True)
class Rule:
    kind:str='coh'
    tau:float=1.
    g:float=.12
    lam:float=2.25
    R:int=2
    d:float=.74
    width:int=15
    tiles:bool=False
    phase:str='triple'
    base:float=.65
    gain:float=.5
    beta:float=0.
    extra:float=0.
    movable:bool=False
@lru_cache(None)
def native():
    lib=ct.CDLL(str(HERE/'libtri.so'));i,p,z=ct.c_int,ct.c_void_p,ct.c_double
    lib.execute.argtypes=[i,i,p,p,z,z,i,i,i,ct.c_uint64,p,p];lib.execute.restype=None
    lib.cap.argtypes=[i,i,p,p,p,p];lib.cap.restype=None
    return lib
def run(f,ph,r,shots=64,seed=1417,raw=False):
    f=np.ascontiguousarray(f,dtype=float);ph=np.ascontiguousarray(ph,dtype=float);m=len(f);B=r.width
    if f.shape!=(m,) or ph.shape!=(m,) or not m or not np.isfinite(ph).all() or not np.isfinite(f).all() or abs(f).max()>1.+1.e-12:raise ValueError('Invalid site inputs')
    if type(shots)!=int or not 0<=shots<=10**7 or m*shots>=2**31 or type(B)!=int or not 1<=B<=20 or type(r.R)!=int or not 0<=r.R<=1024 or not np.isfinite([r.g,r.d]).all():raise ValueError('Check width, gate and readout parameters')
    if raw and shots==0:raise ValueError('Use a positive number of shots to get a record')
    y=np.zeros(m);w=np.empty((shots,m),np.uint8) if raw else None
    native().execute(m,min(B,m),f.ctypes.data,ph.ctypes.data,r.g,r.d,r.R,shots,SAMPLED.index(r.kind),int(seed),y.ctypes.data,w.ctypes.data if raw else None)
    return (y,w) if raw else y
def read_words(w):
    w=np.asarray(w)
    if w.ndim!=2 or not w.size or w.dtype.kind not in 'iub' or w.min()<0 or w.max()>1:raise ValueError('One binary word per shot')
    return 1.-2.*w.mean(0)
@lru_cache(None)
def order(g):
    ids=np.arange(1,g.M);ix=(ids[:,None]>>(g.bits*np.arange(g.d)))&(g.B-1)
    return ids[np.lexsort((ids,(ix!=0).sum(1),np.floor(np.log2(ix.max(1)))))]
def source(g,X):
    X=np.asarray(X,float)
    if len(X)<16 or not 2<=g.m<=16 or g.bits<1 or g.d<2:raise ValueError('Use at least 16 rows, d>=2 and 2 to 16 address bits')
    p=model.pilot(g,X)[1];ids=order(g)
    parts=np.array_split(X,3)
    v=np.stack([fwht(g.counts(u).astype(float))/np.sqrt(len(u)) for u in parts],axis=1)
    c=walsh(np.sqrt(p));ix=np.argsort(-np.abs(c[ids]),kind="stable")
    return p,c,v[ids],ids,tuple(map(len,parts)),ix
@lru_cache(128)
def nu(n,tau):
    j=np.arange(n+1);v=(2.*j-n)**2
    return float(binom.pmf(j,n,.5)@(v/(v+n*tau*tau)))
def features(src,tau):
    if not np.isfinite(tau) or tau<=0:raise ValueError('tau must be positive')
    u=src[2]/np.hypot(src[2],tau);a,b,c=u.T
    ab,bc,ca=a*b,b*c,c*a
    f=(ab+bc+ca)/3.
    va,vb,vc=[nu(n,tau) for n in src[4]]
    t=(ab*(c*c-vc)+bc*(a*a-va)+ca*(b*b-vb))/3.
    return dict(f=f,triple=t,uncentered=a*b*c*(a+b+c)/3.,power=(a*a+b*b+c*c)/3.)
def sites(src,r,feat=None):
    if r.movable:
        if r.tiles:raise ValueError('Use a single connected register with movable selection')
        f=(features(src,r.tau) if feat is None else feat)['f']
        h=cap(f,r.base,r.gain)[0];a=abs(src[1][src[3]])
        priority=a*h*(1.-h)*np.maximum(0.,1.-f*f)
        return np.lexsort((np.arange(len(a)),-a,-priority))[:r.width]
    return np.arange(len(src[3])) if r.tiles else src[5][:r.width]
def inputs(src,r,feat=None):
    w=features(src,r.tau) if feat is None else feat
    k=sites(src,r,w);return w['f'][k],r.lam*w[r.phase][k],k
@lru_cache(64)
def matchings(m,B):
    pairs=[]
    for b in range((min(m,B)-1).bit_length()):
        h=1<<b;i=np.arange(m-h);i=i[((i%B)&h==0)&(i%B+h<B)]
        pairs.append((i,i+h))
    return pairs
def product(f,ph,r):
    z=f.copy();w=np.sqrt(np.maximum(0.,1.-z*z))*np.exp(1j*ph)
    c,s=np.cos(r.g),np.sin(r.g);p,t=np.cos(r.d),np.sin(r.d)
    for _ in range(r.R):
        for i,j in matchings(len(z),r.width):
            a,b=z[i],z[j];u,v=w[i],w[j]
            dz=s*s*(b-a)+c*s*(u*v.conj()).imag
            z[i],z[j]=a+dz,b-dz
            w[i]=c*u*(p+1j*t*b)+s*v*(t-1j*p*a)
            w[j]=c*v*(p+1j*t*a)+s*u*(t-1j*p*b)
    return z
def score(src,r,shots=64,seed=1417,feat=None):
    v=features(src,r.tau) if feat is None else feat
    if r.kind=='direct':return v['f']+r.beta*v['power']+r.extra*v['triple']
    f,p,k=inputs(src,r,v);z=v['f'].copy()
    if r.kind=='product':z[k]=product(f,p,r)
    else:
        if r.kind in ['ideal','mix']:
            shots=0;r=replace(r,kind='coh' if r.kind=='ideal' else 'deph')
        z[k]=run(f,p,r,shots,seed)
    return z
def cap(z,base,gain):
    z,b,g=(np.ascontiguousarray(a,dtype=float).ravel() for a in (z,base,gain))
    if not len(z) or len(b)!=len(g) or not np.isfinite(z).all() or not (np.isfinite(g)&(g>=0)&(b>=0)&(b<=1)).all():raise ValueError('Invalid projection parameters')
    y=np.empty((len(b),len(z)))
    native().cap(len(z),len(b),z.ctypes.data,b.ctypes.data,g.ctypes.data,y.ctypes.data)
    if abs(y.mean(1)-b).max()>1.e-10:raise ArithmeticError('Failed budget projection')
    return y
def decode(src,r,z):
    c=src[1];w=np.ones_like(c);w[src[3]]=cap(z,r.base,r.gain)[0]
    v=walsh(w*c)**2
    return v/v.sum()
def fit(g,X,r,shots=64,seed=1417):
    s=source(g,X);return decode(s,r,score(s,r,shots,seed))
@lru_cache(None)
def fitted(n,key='coh'):
    rules=json.loads((HERE/'tri_policy.json').read_text())
    return Rule(**rules[min(rules,key=lambda j:abs(np.log(int(j)/n)))][key])
def setup(X,bits,key):
    X=np.asarray(X,float)
    if X.ndim!=2 or type(bits)!=int:raise ValueError('Use a numeric matrix and integer address bits')
    return Grid(X.shape[1],bits),X,key if isinstance(key,Rule) else fitted(len(X),key)
def estimate(X,bits=3,key='coh',shots=64,seed=1417):
    g,X,r=setup(X,bits,key);return g,fit(g,X,r,shots,seed)
def programs(X,bits=3,key='coh',shots=64,seed=1417):
    """Return site offset, reps and QASM. In a tiled execution run each tile separately."""
    from tri_gate.build import circuit
    g,X,r=setup(X,bits,key);f,p,k=inputs(source(g,X),r)
    if r.kind not in SAMPLED or type(shots)!=int or shots<=0:raise ValueError('Choose a circuit rule and positive shot count')
    rng=np.random.default_rng(seed)
    for o in range(0,len(k),r.width):
        m=min(r.width,len(k)-o);L=(m-1).bit_length();R=r.R if r.kind!='bare' else 0
        masked=r.kind=='deph' or (r.kind=='cut' and R>1)
        for j in range(shots if masked else 1):
            masks=[int(rng.integers(1<<m)) if r.kind=='deph' or (r.kind=='cut' and t>=L) else 0 for t in range(L*R)]
            yield o,1 if masked else shots,circuit(f[o:o+m].tolist(),p[o:o+m].tolist(),r.g,r.d,R,masks)
def from_words(X,words,bits=3,key='coh'):
    g,X,r=setup(X,bits,key);s=source(g,X);k=sites(s,r);z=features(s,r.tau)['f'];u=read_words(words)
    if len(k)!=len(u):raise ValueError('Use the complete set of active wires')
    z[k]=u;return g,decode(s,r,z)
