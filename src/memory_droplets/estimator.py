"""Final two-subspace estimator. Fixed settings were chosen in refine.py and tune.py."""
import numpy as np
import turns as t,phase,model,pulse_gate
from roots import Grid
from dataclasses import dataclass
PAIR=('PQ',.75,.5,.125)
FIXED=('QP',.375,.625)
DEPH=('PQ',.75,.5)
SHRINK=('PQ',.30,.20)
SINGLE=('PQ',.75,0.)
def setup(g,X):return t.Features(g,t.source(g,X))
def fit_angles(C):
    d,r,u=phase.profile(C.info(),C.target,PAIR[1],PAIR[2],False)
    return d,r,PAIR[3]*u
def classical(C):
    d,r,u=fit_angles(C)
    return np.maximum(d+u*r,0)
def dephased(C):
    x=C.s;u=C.P(x);v=C.Q(x);z=C.Q(u)
    a,b=DEPH[1:]
    i,j=np.sin(a/2)**2,np.sin(b/2)**2
    return (1-i)*(1-j)*x*x+i*(1-j)*(x-2*u)**2+(1-i)*j*(x-2*v)**2+i*j*(x-2*u-2*v+4*z)**2
@dataclass
class Fitted:
    C:t.Plan
    tilt:float
    def spec(self,mode):
        seq=phase.seq(*PAIR[:3]);deph=()
        if mode=='reverse':seq=seq[::-1]
        elif mode=='dephased':deph=(1,)
        elif mode!='coherent':raise ValueError(mode)
        return seq,self.tilt,deph
    def law(self,mode='coherent'):
        # For dephasing, this also includes the unobserved environment states.
        return self.C.law(*self.spec(mode))
    def qasm(self,mode='coherent'):
        C=self.C
        return pulse_gate.qasm(C.g,C.p,C.wp,C.fq,*self.spec(mode))
    def from_counts(self,counts):
        z=np.zeros(self.C.g.M)
        for word,count in counts.items():
            ix=int(word.replace(' ',''),2) if isinstance(word,str) else int(word)
            if not 0<=ix<len(z) or int(count)!=count or count<0:raise ValueError('Invalid word or count')
            z[ix]+=count
        if z.sum()==0:raise ValueError('Empty histogram')
        return z/z.sum()
    def query(self,Q,masses=None):
        return model.query(self.C.g,self.law() if masses is None else masses,np.asarray(Q,float))

def fit(C):
    return Fitted(C,float(np.arccos(fit_angles(C)[2])))
def learn(X,bits):
    X=np.asarray(X,float)
    if X.ndim!=2 or len(X)<16 or X.shape[1]<1 or int(bits)!=bits or bits<1:
        raise ValueError('Supply at least 16 points and positive integral bits per coordinate')
    return fit(setup(Grid(X.shape[1],int(bits)),X).build(1.))
