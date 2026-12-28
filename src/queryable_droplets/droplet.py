"""Streaming binary Droplets. Learn compact conditional factors, never a joint grid.

Backends 'collision' and 'shots' simulate the population channel. 'count' uses
classical arithmetic. 'submit' sends actual serialized two-qubit circuits.
'digital' sends a Fourier counter circuit for each nonempty conditional split.
"""
import ctypes,os
from pathlib import Path
from dataclasses import dataclass
import numpy as np

lib=Path(__file__).with_name('stream.so')
native=lib.exists() and os.environ.get('PYTHON_ONLY')!='1'
if native:
    ptr=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
    dptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    run=ctypes.CDLL(str(lib)).learn
    run.argtypes=[ctypes.c_int]*4+[ptr,ptr,dptr,ptr]
    run.restype=None

def bins(X,B,d=None):
    X=np.asarray(X,dtype=float)
    if X.ndim!=2 or (d is not None and X.shape[1]!=d) or X.size==0 or not (X.min()>=0 and X.max()<1):
        raise ValueError('Expected nonempty finite rows in [0,1)^d.')
    return np.asarray(X.T*B,dtype=np.int64,order='C')

def streams(a,y,B):
    out={}
    for c,value in zip(a.tolist(),y.tolist()):
        i=c*(B-1);node=0
        for r in range(B.bit_length()-2,-1,-1):
            bit=(value>>r)&1
            out.setdefault(i+node,[]).append(bit)
            node=2*node+1+bit
    return out

def prior(B,i):
    return B >> ((i%(B-1)+1).bit_length())

def _local(a,y,B,C,collision):
    if a.shape!=y.shape or a.ndim!=1 or len(y)>=2**31 or B<2 or B&(B-1) or B>4096 or C<1 or C>B:
        raise ValueError('Invalid internal layout.')
    if len(y) and (a.min()<0 or a.max()>=C or y.min()<0 or y.max()>=B):
        raise ValueError('Invalid conditional address.')
    p=np.empty(C*(B-1))
    v=np.zeros(p.size,dtype=np.int64)
    if native:
        run(int(collision),len(y),B.bit_length()-1,C,a,y,p,v)
    else:
        p.fill(.5)
        for i,z in streams(a,y,B).items():
            v[i]=len(z);w=prior(B,i)
            if collision:
                for t,bit in enumerate(z,1):p[i]+=(bit-p[i])/(w+t)
            else:p[i]=(sum(z)+.5*w)/(len(z)+w)
    return p,v

def table(p,B,C):
    # Only local conditionals are materialized, at most B by B for standard models.
    z=np.ones((C,1));p=p.reshape(C,B-1)
    for j in range(B.bit_length()-1):
        h=1<<j;v=p[:,h-1:2*h-1];w=np.empty((C,2*h))
        w[:,0::2]=z*(1-v);w[:,1::2]=z*v
        z=w
    return z

class Engine:
    def __init__(self,kind,shots,rng,submit):
        if kind not in ('count','collision','shots','submit','digital','hist','countshots'):raise ValueError(kind)
        if shots<1 or not isinstance(shots,(int,np.integer)):raise ValueError('Choose a positive integer shot count.')
        self.kind=kind;self.shots=shots;self.rng=np.random.default_rng(rng);self.submit=submit
        self.resources=dict(splits=0,collisions=0,banks=0,depth=0,ones_read=0)
    def factor(self,a,y,B,C):
        if self.kind=='hist':
            n=np.bincount(a*B+y,minlength=C*B).reshape(C,B)
            return (n+.5)/(n.sum(1,keepdims=True)+.5*B)
        if self.kind in ('submit','digital'):
            import circuit
            p=np.full(C*(B-1),.5);v=np.zeros(len(p),dtype=np.int64)
            for i,z in streams(a,y,B).items():
                w=prior(B,i);v[i]=len(z)
                if self.kind=='digital':
                    import counter
                    text=counter.export(z)
                    width=len(z).bit_length()
                    raw=np.asarray(self.submit(text,1))
                    if raw.shape!=(1<<width,) or raw.dtype.kind not in 'iu' or raw.min()<0 or sum(map(int,raw))!=1:
                        raise ValueError('Expected all outcomes of the single counter read.')
                    # In ideal operation the integer lies in [0,n]. Clamp faults, never discard.
                    count=min(len(z),int(raw.argmax()))
                    p[i]=(count+.5*w)/(len(z)+w)
                else:
                    raw=np.asarray(self.submit(circuit.export(z,w),self.shots))
                    if raw.shape!=(2,) or raw.dtype.kind not in 'iu' or raw.min()<0 or sum(map(int,raw))!=self.shots:
                        raise ValueError('Return both raw integer counts for every shot.')
                    self.resources['ones_read']+=int(raw[1])
                    p[i]=raw[1]/self.shots
        else:
            p,v=_local(a,y,B,C,self.kind not in ('count','countshots'))
            if self.kind in ('shots','countshots'):
                hit=v>0
                # Canonical arithmetic for identical RNG tapes. The exact numerator
                # is always a multiple of one half. Avoid rounding at binomial
                # generator branch points without changing any physical shot.
                levels=np.arange(1,B)
                mass=v+np.tile(B>>(np.floor(np.log2(levels)).astype(int)+1),C)
                p=np.rint(2*mass*p)/(2*mass)
                z=self.rng.binomial(self.shots,p[hit])
                p[hit]=z/self.shots
                self.resources['ones_read']+=int(z.sum())
        r=self.resources;r['splits']+=int(np.count_nonzero(v));r['collisions']+=int(v.sum())
        r['banks']+=1;r['depth']=max(r['depth'],int(v.max()))
        return table(p,B,C)

def policies(j,expanded=True):
    if j==0:return ('own',)
    if j==1:return ('own','previous','delta')
    options=('own','previous','delta','sumdelta')
    if expanded:
        options+=tuple('parent'+str(i) for i in range(j-1))+('coarse',)
    return options

def route(key,j,Z,total,B):
    if key=='previous':return Z[j-1],Z[j],B
    if key.startswith('parent'):return Z[int(key[6:])],Z[j],B
    if key=='coarse':
        # Multivariate context from the leading bit of recent predecessors.
        h=min(j,B.bit_length()-1);v=np.zeros_like(Z[0])
        for i in range(j-h,j):v=(v<<1)+(Z[i]>=(B//2))
        return v,Z[j],1<<h
    if key=='own':y=Z[j]
    elif key=='delta':y=(Z[j]-Z[j-1])&(B-1)
    elif key=='sumdelta':y=(Z[j]-total)&(B-1)
    else:raise ValueError(key)
    return np.zeros_like(y),y,1

@dataclass
class Model:
    B:int
    factors:tuple
    resources:dict
    @property
    def size(self):
        return sum(t.size for key,t in self.factors)
    @property
    def rules(self):
        return [k for k,t in self.factors]
    def logpdf(self,X):
        return self.pdf(X,logs=True)
    def pdf(self,X,logs=False):
        Z=bins(X,self.B,len(self.factors))
        out=np.zeros(Z.shape[1]) if logs else np.ones(Z.shape[1])
        total=np.zeros_like(Z[0])
        for j,(key,t) in enumerate(self.factors):
            if key!='flat':
                a,y,_=route(key,j,Z,total,self.B)
                f=self.B*t[a,y]
                if logs:
                    with np.errstate(divide='ignore'):out+=np.log(f)
                else:out*=f
            total+=Z[j]
        return out
    def draw(self,n,rng=None):
        rng=np.random.default_rng(rng)
        B=self.B;out=np.empty((len(self.factors),n),dtype=np.int64)
        total=np.zeros(n,dtype=np.int64)
        for j,(key,t) in enumerate(self.factors):
            if key=='flat':u=rng.integers(B,size=n)
            else:
                a=route(key,j,out,total,B)[0] if key=='previous' or key=='coarse' or key.startswith('parent') else np.zeros(n,dtype=np.int64)
                v=rng.random(n)
                u=(v[:,None]>=np.cumsum(t,axis=1)[a,:-1]).sum(1)
                if key=='delta':u=(u+out[j-1])&(B-1)
                if key=='sumdelta':u=(u+total)&(B-1)
            total+=u;out[j]=u
        return (out.T+rng.random((n,len(out))))/B

def fit(X,bits,kind='shots',shots=4096,rng=101,submit=None,expanded=True):
    if not isinstance(bits,(int,np.integer)) or not 1<=bits<=12:raise ValueError('Use 1 to 12 bits for this implementation.')
    B=1<<int(bits);Z=bins(X,B);d,n=Z.shape
    if n<4:raise ValueError('At least four rows are needed for validation.')
    eng=Engine(kind,shots,rng,submit)
    cut=3*n//4;total=np.zeros_like(Z[0]);factors=[]
    for j in range(d):
        best=0.;pick='flat'
        for key in policies(j,expanded):
            a,y,C=route(key,j,Z,total,B)
            t=eng.factor(a[:cut],y[:cut],B,C)
            # Select by held-out conditional log score. The floor is never used for prediction.
            score=np.log(.999*B*t[a[cut:],y[cut:]]+.001).sum()
            if score>best+1.e-10:pick=key;best=score
        if pick=='flat':t=np.empty((0,B))
        else:t=eng.factor(*route_args(pick,j,Z,total,B))
        factors.append((pick,t));total+=Z[j]
    return Model(B,tuple(factors),eng.resources.copy())

def route_args(key,j,Z,total,B):
    a,y,C=route(key,j,Z,total,B)
    return a,y,B,C
