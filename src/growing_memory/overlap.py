"""Overlapping AB, BC, CA rotations. The two-copy walk needs only four address vectors."""
from dataclasses import dataclass
from itertools import combinations,product
from functools import cached_property
import numpy as np
import many,model,turns
import cut_gate,phase_gate
ORDER=(2,0,1)  # index = omitted block
def split(d,b):
    if d==2:
        if b<2:raise ValueError('need at least three address bits in three blocks')
        return b,b//2,b-b//2
    return tuple(len(z)*b for z in np.array_split(np.arange(d),3))
def clean(q):
    if q.min() < -2e-10 or np.max(abs(q.sum(-1)-1))>2e-9:raise ArithmeticError('invalid law')
    q=np.maximum(q,0.)
    return q/q.sum(-1,keepdims=True)
def positive(q):
    q=np.maximum(q,0.)
    return q/q.sum(-1,keepdims=True)
def proj(x,i):return np.moveaxis(x,i,-1).reshape(-1,x.shape[i])
def back(x,z,i):
    return np.moveaxis(z.reshape([x.shape[j] for j in range(3) if j!=i]+[x.shape[i]]),-1,i)
def flat(v):return v.T.ravel()
def norm2(v):return v.real**2+v.imag**2
def pair(a,b,i,j,x):
    # i and j are the two omitted blocks. Contract the shared block in batches.
    order=(i,j,3-i-j);X=x.transpose(order)
    L=a.transpose(order).transpose(0,2,1)@X
    R=b.transpose(order).transpose(1,2,0)@X.transpose(1,0,2)
    z=(L.transpose(2,0,1)@R.conj().transpose(2,1,0)).transpose(1,2,0)
    return z.transpose(np.argsort(order))

class Cuts:
    def __init__(self,p,bits):
        self.p=np.asarray(p,float);self.bits=tuple(bits)
        if len(bits)!=3 or min(bits)<1 or 2**sum(bits)!=len(p):raise ValueError('three nonempty blocks needed')
        self.x=np.sqrt(self.p).reshape(tuple(1<<j for j in bits[::-1])).T.copy()
        self.X=[proj(self.x,i) for i in range(3)]
        self.masks=[int((len(p)-1)^(((1<<b)-1)<<sum(bits[:i]))) for i,b in enumerate(bits)]
    def H(self,i,a):
        X=self.X[i];y=proj(a,i)
        return back(self.x,X@(X.T@y),i)
    def marginal(self,i,a):
        X=self.X[i];W=proj(a,i)
        return back(self.x,(X*X).sum(1)[:,None]*norm2(W).sum(0),i)
    @cached_property
    def spec(self):
        return [np.linalg.svd(X,full_matrices=False)[:2] for X in self.X]
    def apply(self,a,i,t):
        U,s=self.spec[i]
        Y=proj(a,i);Z=U.T@Y
        return back(self.x,Y+U@(np.expm1(-1j*t*s**2)[:,None]*Z),i)
    def phase(self,t,order=ORDER,signs=None):
        a=self.x
        if signs is None:signs=[1]*len(order)
        for i,s in zip(order,signs,strict=True):a=self.apply(a,i,t*s)
        return clean(flat(norm2(a)))
    def phase_noise(self,t,order=ORDER):
        # Simultaneous sign reversal conjugates amplitudes, so only half the paths are needed.
        return np.mean([self.phase(t,order,(1,)+ss) for ss in product((1,-1),repeat=len(order)-1)],0)
    def phase2(self,order=ORDER):
        v=np.zeros_like(self.x);w=np.zeros_like(v)
        for i in order:
            a=self.H(i,self.x);w+=self.H(i,a+2*v);v+=a
        return flat(v*v-self.x*w)
    def pseq(self,t,order=ORDER):return [(self.masks[i],float(t)) for i in order]
    def seq(self,a,b,order=ORDER):
        return [e for i in order for e in [(self.masks[i],float(a)),('Z',float(b))]][:-1]
    def step(self,v,i,c,s):
        # v[0] is W, 1..3 correspond to masks BC, CA, AB in XOR order.
        return c*v+s*v[np.arange(4)^(i+1)]
    def reflect(self,v,t):
        z=np.exp(2j*t)
        if abs(z-1)<1.e-14:return v
        a=z*v
        a[0]=v[0]+(1-z)*sum(self.H(i,v[i+1]) for i in range(3))
        return a
    def start(self):
        v=np.zeros((4,)+self.x.shape,complex);v[0]=self.x
        return v
    def state(self,a,b,order=ORDER,offset=None):
        v=self.start()
        for j,i in enumerate(order):
            if j:v=self.reflect(v,b+(0. if offset is None else offset[j-1]))
            v=self.step(v,i,np.cos(a),-1j*np.sin(a))
        return v
    def law(self,v):
        q=norm2(v[0])
        for i in range(3):
            q+=self.marginal(i,v[i+1])+2*(v[0].conj()*self.H(i,v[i+1])).real
        for i,j in combinations(range(3),2):q+=2*pair(v[i+1],v[j+1],i,j,self.x).real
        return clean(flat(q))
    def walk(self,a,b,order=ORDER):
        return self.law(self.state(a,b,order))
    def recorded(self,a,order=ORDER):
        return np.mean([self.law(self.state(a,0.,order,v)) for v in product((0.,np.pi/2),repeat=len(order)-1)],0)
    def word_table(self,order=ORDER):
        # Average the 32 real identity/involution words by numbers of swaps and reflections.
        tab=np.zeros((4,3,len(self.p)))
        for bits in product((0,1),repeat=5):
            v=self.start().real
            for j,i in enumerate(order):
                if j and bits[2*j-1]:
                    v[0]+=2*sum(self.H(k,v[k+1]) for k in range(3));v[1:]*=-1
                if bits[2*j]:v=v[np.arange(4)^(i+1)]
            tab[sum(bits[::2]),sum(bits[1::2])]+=self.law(v)
        return tab
    def walk2(self,order=ORDER):
        # Constant, cos(2b) and cos(4b) parts of the a^2 coefficient.
        x=self.x;y=[self.H(i,x) for i in range(3)]
        T=np.zeros((3,)+x.shape)
        T[0]=sum(self.marginal(i,x) for i in range(3))-3*x*x
        for l,r in combinations(range(3),2):
            i=order[l];j=order[r];k=3-i-j
            f=y[i]*y[j]-x*self.H(j,y[i]);T[0]+=2*f
            T[r-l]+=2*(pair(x,x,i,j,x)-x*y[k]-f)
        return np.stack([flat(z) for z in T])

def mixweights(a,b):
    s=np.sin(a)**2;t=np.sin(b)**2
    return np.array([s**i*(1-s)**(3-i)*t**j*(1-t)**(2-j) for i in range(4) for j in range(3)])
def mix(tab,a,b):return clean(mixweights(a,b)@tab.reshape(12,-1))
def w2weights(a,b):return a*a*np.array([1.,np.cos(2*b),np.cos(4*b)])
def w2(p,T,a,b):return positive(p+w2weights(a,b)@T)
@dataclass
class Fit(many.Fit):
    @cached_property
    def cuts(self):return Cuts(self.p,split(self.g.d,self.g.bits))
    def program(self,a,b,record='none',order=ORDER):
        return cut_gate.compile_qasm(self.p,self.cuts.seq(a,b,order),record)
    def phase_program(self,t,order=ORDER):return phase_gate.compile_qasm(self.p,self.cuts.pseq(t,order))
    def law(self,a,b,record='none',order=ORDER):
        if record=='none':return self.cuts.walk(a,b,order)
        if record=='return':return self.cuts.recorded(a,order)
        if record in ('mix','all'):
            if record=='all':a=b=np.pi/4
            return mix(self.cuts.word_table(order),a,b)
        raise ValueError(record)
def fit(data,bits):
    f=many.fit(data,bits)
    split(f.g.d,f.g.bits)
    return Fit(f.g,f.p)

def diag_phase2(C):
    v=np.zeros_like(C.x)
    for i in range(3):
        y=C.H(i,C.x)
        v+=y*y-C.x*C.H(i,y)
    return flat(v)
