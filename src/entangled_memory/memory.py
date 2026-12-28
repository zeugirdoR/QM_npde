"""Persistent spin memory for compact conditional density estimation with ordinary rows.

The fast simulator evolves the symmetric spin state per occupied split.
A submit callback can instead execute the unrolled OpenQASM 2 programs.
"""
import ctypes, os
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import gates
lib=Path(__file__).with_name('spin.so')
native=lib.exists() and os.environ.get('PYTHON_ONLY')!='1'
if native:
    ptr=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
    dptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    _run=ctypes.CDLL(str(lib)).run_bank
    _run.argtypes=[ctypes.c_int]*4+[ptr,ptr,ctypes.c_double,ctypes.c_double,dptr,ptr]
    _run.restype=ctypes.c_int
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

def table(p,B,C):
    # Only local conditionals are materialized, at most B by B for standard models.
    z=np.ones((C,1));p=p.reshape(C,B-1)
    for j in range(B.bit_length()-1):
        h=1<<j;v=p[:,h-1:2*h-1];w=np.empty((C,2*h))
        w[:,0::2]=z*(1-v);w[:,1::2]=z*v
        z=w
    return z

def pmfs(a,y,B,C,K,scale=1.,twist=1.):
    if a.shape!=y.shape or y.ndim!=1 or len(y)>=2**31 or B<2 or B&(B-1) or B>1024 or C<1 or C>B or K<2:
        raise ValueError('Invalid layout')
    v=np.zeros(C*(B-1),np.int64);mass=np.zeros((len(v),K+1))
    if native and K in (2,3,4,5,6,7,8,10,12,16,24,32,34):
        code=_run(K,len(y),B.bit_length()-1,C,a,y,scale,twist,mass,v)
        if code:raise ValueError('Invalid bank input')
    else:
        for i,z in streams(a,y,B).items():
            v[i]=len(z);mass[i]=np.abs(gates.symmetric(z,prior(B,i),K,scale,twist))**2
    keep=v>0;tot=mass.sum(1)
    drift=float(np.max(np.abs(tot[keep]-1),initial=0.))
    if not np.isfinite(drift) or drift>1e-7:raise ArithmeticError('Norm drift')
    mass[keep]/=tot[keep,None]
    return mass,v,drift

def sine(a,y,B,C,scale=1.):
    # Exact no-twist response, evaluated by counting.
    blocks=np.bincount(a*B+y,minlength=C*B).reshape(C,B)
    p=np.empty((C,B-1))
    for k in range(B.bit_length()-2,-1,-1):
        left,right=blocks[:,::2],blocks[:,1::2]
        blocks=left+right
        diff=(right-left)/(blocks+(B>>(k+1)))
        p[:,(1<<k)-1:(2<<k)-1]=.5*(1+np.sin(scale*diff))
    return table(p,B,C)

class Engine:
    def __init__(self,K,kind,shots,rng,submit,scale,twist,calibration=None):
        self.calibration=calibration
        self.K=K;self.kind=kind;self.S=shots;self.rng=np.random.default_rng(rng)
        self.submit=submit;self.scale=scale;self.twist=twist
        self.resources=dict(splits=0,updates=0,max_stream=0,drift=0.,shots=0,K=K)
    def factor(self,a,y,B,C):
        K=self.K
        if self.kind=='hist':
            n=np.bincount(a*B+y,minlength=C*B).reshape(C,B)
            return (n+.5)/(n.sum(1,keepdims=True)+.5*B)
        if self.kind=='sine':return sine(a,y,B,C,self.scale)
        p=np.full(C*(B-1),.5)
        if self.kind=='submit':
            v=np.zeros(len(p),dtype=np.int64)
            for i,z in streams(a,y,B).items():
                code=gates.export(z,prior(B,i),K,self.scale,self.twist)
                # A raw integer vector over the measured number of ones, 0,...,K.
                h=np.asarray(self.submit(code,self.S))
                if h.shape!=(K+1,) or h.dtype.kind not in 'iu' or h.min()<0 or sum(map(int,h))!=self.S:
                    raise ValueError('Every measurement must be counted by Hamming weight.')
                p[i]=sum((K-j)*int(c) for j,c in enumerate(h))/(K*self.S)
                v[i]=len(z)
        else:
            pmf,v,drift=pmfs(a,y,B,C,K,self.scale,self.twist)
            self.resources['drift']=max(self.resources['drift'],drift)
            hit=v>0
            if self.kind=='shots':
                draws=self.rng.multinomial(self.S,pmf[hit])
                p[hit]=(draws@np.arange(K,-1,-1))/(self.S*K)
            else:p[hit]=pmf[hit]@np.linspace(1.,0.,K+1)
        r=self.resources
        r['updates']+=int(v.sum());r['splits']+=int(np.count_nonzero(v))
        r['max_stream']=max(int(v.max()),r['max_stream'])
        if self.kind in ('submit','shots'):r['shots']=self.S*r['splits']
        if self.calibration is not None:
            p=self.calibration(p,v,B)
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

def fit(X,bits,kind='shots',shots=4096,rng=101,submit=None,expanded=True,K=None,scale=1.,twist=1.,calibration=None):
    if not isinstance(bits,(int,np.integer)) or not 1<=bits<=10:raise ValueError('Use 1 to 10 bits for this implementation.')
    B=1<<int(bits);Z=bins(X,B);d,n=Z.shape
    if n<4:raise ValueError('At least four rows are needed for validation.')
    if kind not in ('hist','sine','ideal','shots','submit'):raise ValueError('Unknown backend.')
    if K is None:K=d+2
    if not isinstance(K,(int,np.integer)) or K<2 or not isinstance(shots,(int,np.integer)) or shots<1:
        raise ValueError('Check the width and shot budget.')
    if not np.isfinite(scale) or not np.isfinite(twist):raise ValueError('Need finite pulse areas.')
    eng=Engine(K,kind,shots,rng,submit,scale,twist,calibration)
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
