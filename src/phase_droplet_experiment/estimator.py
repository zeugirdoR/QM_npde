"""Compact, queryable multivariate densities from local, normalized Droplet decisions."""
import numpy as np
from dataclasses import dataclass
import phase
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

def counts(a,y,B,C):
    # Create the sufficient statistics of each active binary split without a global table.
    shape=C,B-1
    n=np.empty(shape,dtype=np.int64);k=np.empty_like(n)
    v=np.bincount(a*B+y,minlength=C*B).reshape(C,B)
    for level in range(B.bit_length()-2,-1,-1):
        lo,hi=v[:,::2],v[:,1::2];v=lo+hi
        region=slice((1<<level)-1,(2<<level)-1)
        n[:,region]=v;k[:,region]=hi
    return k,n

def drive(k,n,B):
    w=B>>(np.floor(np.log2(np.arange(1,B))).astype(int)+1)
    return (k+.5*w)/(n+w)

def bank(z,w):
    z=np.asarray(z,np.int8)
    return np.concatenate([z,z,np.zeros(w,dtype=np.int8),np.ones(w,dtype=np.int8)])
def rawcounts(z,rng,S):
    return z[rng.integers(len(z),size=(S,phase.M))].sum(axis=1)
class Engine:
    def __init__(self,kind,shots,rng,submit):
        self.kind=kind;self.S=shots;self.rng=np.random.default_rng(rng)
        self.submit=submit
        self.resources=dict(splits=0,shots=0,draws=0,ones=0)
    def factor(self,a,y,B,C):
        if self.kind=='hist':
            n=np.bincount(a*B+y,minlength=C*B).reshape(C,B)
            return (n+.5)/(n.sum(1,keepdims=True)+.5*B)
        if self.kind in ('submit','tapes'):
            q=np.full(C*(B-1),.5)
            pools=streams(np.zeros_like(a),y,B) if C>1 else {}
            for i,z in streams(a,y,B).items():
                w=prior(B,i);n=len(z)
                local=bank(z,w)
                ref=bank(pools[i%(B-1)],w) if C>1 else np.array([0,1],np.int8)
                ks=rawcounts(local,self.rng,self.S);ls=rawcounts(ref,self.rng,self.S)
                if self.kind=='tapes':
                    one=int((self.rng.random(self.S)<phase.single(ks,ls,n)).sum())
                else:
                    one=0
                    for k,l in zip(ks,ls):
                        raw=np.asarray(self.submit(phase.export(k,l,n),1))
                        if raw.shape!=(2,) or raw.dtype.kind not in 'iu' or raw.min()<0 or sum(map(int,raw))!=1:
                            raise ValueError('Return both counts for one shot.')
                        one+=int(raw[1])
                self._book(1,one)
                q[i]=one/self.S
            return table(q,B,C)
        k,n=counts(a,y,B,C);t=drive(k,n,B)
        r=np.broadcast_to(drive(k.sum(0),n.sum(0),B) if C>1 else .5,n.shape)
        if self.kind=='pool':
            q=t+.5*phase.gains(n)*(r-t)
            q[n==0]=.5
            return table(q,B,C)
        if self.kind=='angle':
            q=np.sin(phase.theta(t)+.5*phase.gains(n)*(phase.theta(r)-phase.theta(t)))**2
            q[n==0]=.5
            return table(q,B,C)
        keep=n>0;q=np.full(n.shape,.5)
        q[keep]=phase.response(t[keep],r[keep],n[keep],self.kind)
        if self.kind in ('shots','product_shots','dephase_shots'):
            draws=self.rng.binomial(self.S,q[keep])
            self._book(len(draws),int(draws.sum()))
            q[keep]=draws/self.S
        return table(q,B,C)
    def _book(self,splits,ones):
        r=self.resources;r['splits']+=splits;r['shots']+=self.S*splits
        r['draws']=2*phase.M*r['shots'];r['ones']+=ones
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
    if not isinstance(bits,(int,np.integer)) or not 1<=bits<=10:raise ValueError('Use 1 to 10 bits for this implementation.')
    B=1<<int(bits);Z=bins(X,B);d,n=Z.shape
    if n<4:raise ValueError('At least four rows are needed for validation.')
    if kind not in ('pool','angle','hist','ideal','shots','tapes','submit','dephase','product','weak','strong','always','plain','dephase_shots','product_shots'):raise ValueError('Unknown method.')
    if not isinstance(shots,(int,np.integer)) or shots<1:raise ValueError('Use a positive integer shot count.')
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
