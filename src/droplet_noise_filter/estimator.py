"""Final phase-protected estimator, all-input classical evaluation and circuit export."""
from dataclasses import dataclass
import numpy as np,echo as e,echo_gate,model
from roots import Grid
@dataclass
class Fitted:
    grid:Grid
    p:np.ndarray
    shifts:list
    def law(self,mode='coherent'):
        if mode not in ('coherent','dephased','retuned','one'):raise ValueError(mode)
        return e.mix(self.p,self.shifts,.25 if mode=='dephased' else .5)
    def qasm(self,mode='coherent'):
        if mode=='retuned':
            return echo_gate.qasm(self.p,self.shifts,[np.pi]*len(self.shifts),'dephased')
        return echo_gate.qasm(self.p,self.shifts,mode=mode)
    def from_counts(self,counts,pool=False):
        v=np.zeros(self.grid.M)
        for key,n in counts.items():
            i=int(key.replace(' ',''),2) if isinstance(key,str) else int(key)
            if not 0<=i<len(v) or n<0 or int(n)!=n:raise ValueError('Invalid address or count')
            v[i]+=n
        if not v.sum():raise ValueError('Empty output')
        v/=v.sum()
        return e.mix(v,self.shifts) if pool else v
    def query(self,Q,masses=None):
        return model.query(self.grid,self.law() if masses is None else masses,np.asarray(Q,float))
    def sample(self,n,rng):
        x=rng.choice(self.grid.M,n,p=self.p)
        for h in self.shifts:x^=h*rng.integers(0,2,n)
        return x
def learn(X,bits):
    X=np.asarray(X,float)
    if X.ndim!=2 or X.shape[1]<1 or len(X)<16 or int(bits)!=bits or bits<1:raise ValueError('Use at least 16 rows and a positive number of bits per dimension.')
    g=Grid(X.shape[1],int(bits))
    return Fitted(g,*e.protected_fit(g,X))
