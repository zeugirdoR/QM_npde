"""Public inference API. Requires observations only. No fitted method accepts a test density."""
from dataclasses import dataclass
import numpy as np
import sectors,correlation as co,cor_gate,ladder,model
from roots import Grid

@dataclass
class Fitted:
    grid:Grid
    plan:co.Plan
    tau:float
    def qasm(self,explicit=True):
        g=self.grid;P=self.plan
        if explicit:return ladder.qasm(P,self.tau,ladder.order(g.d,g.bits))
        return cor_gate.qasm(P.c,P.l,P.p,P.specs(self.tau))
    def law(self):
        return self.plan.law(self.tau)
    def query(self,Q,probs=None):
        if probs is None:probs=self.law()
        return model.query(self.grid,probs,np.asarray(Q,float))
    def from_counts(self,counts):
        """Map all QASM final bitstrings (MSB first) or integer words to a normalized histogram."""
        out=np.zeros(self.grid.M,dtype=float)
        for key,n in counts.items():
            word=int(key.replace(' ',''),2) if isinstance(key,str) else int(key)
            if word<0 or word>=1<<(3*self.grid.m) or int(n)!=n or n<0:raise ValueError('Illegal outcome or frequency')
            out[cor_gate.decode(word,self.grid.m)]+=n
        if out.sum()==0:raise ValueError('Empty histogram')
        return out/out.sum()
    def raw(self,n,rng):
        """Exact classical sampling up to floating point, no discarded samples."""
        P=self.plan;m=P.m;D=P.D;R=1<<P.l
        f=co.W(co.W(P.state(self.tau)).T).T
        yy=rng.choice(f.size,n,p=np.square(f.ravel()))
        offset,x=divmod(yy,D)
        c=rng.integers(D,size=n)
        b=(rng.integers(D//R,size=n)<<P.l)|(offset^(((c>>1)|((c&1)<<(m-1)))&(R-1)))
        a=x^b^c
        return np.stack([a,b,c],axis=1)

def learn(X,bits,tau=1.):
    X=np.asarray(X,float)
    if X.ndim!=2 or len(X)<16 or bits<1 or X.shape[1]*bits<4:
        raise ValueError('Use at least 16 rows and at least four total cell-address bits')
    g=Grid(X.shape[1],bits)
    s,b,*_=sectors.pilots(g,X)
    return Fitted(g,co.Plan(s,b),tau)
