"""Emit an unconditional nearest-neighbor exchange circuit from a real data row."""
import numpy as np
from droplet import Grid,discover,local,character,stratify,pilot,law
from chain_programs.build import circuit
class Plan:
    """One fixed choice of observations, feature and within-sign conditional law."""
    def __init__(self,X,bits=1,conditional=True):
        X=np.asarray(X,float)
        if X.ndim!=2 or X.shape[1]<2 or len(X)<8 or not isinstance(bits,int) or bits<1:
            raise ValueError('Need at least eight rows, two dimensions and an integer grid depth.')
        self.g=g=Grid(X.shape[1],bits)
        if g.m>18:raise ValueError('At most 18 address bits for this explicit table')
        ids=g.labels(X);mid=len(ids)//2
        self.mask=discover(g,ids[:mid])
        self.c=character(g,self.mask)
        self.u=stratify(pilot(g,X) if conditional else None,self.c)
        self.z=local(g,ids[mid:],self.mask)
        self.r=self.z.shape[1]
    def qasm(self,index,t=np.pi/2,flip=0):
        """Choose index in [0,len(plan.z)) uniformly before each run. Use a fair flip to dephase."""
        row=''.join('1' if s<0 else '0' for s in self.z[index])
        return circuit(row,[t]*self.r,flip)
    def draw(self,rng,t=np.pi/2,dephase=False):
        return self.qasm(int(rng.integers(len(self.z))),t,int(rng.integers(2)) if dephase else 0)
    def from_counts(self,zeros,ones):
        """Use every terminal result to set the two stratum masses."""
        if min(zeros,ones)<0 or zeros+ones<=0:raise ValueError('Nonnegative counts with positive total required')
        return law(self.u,self.c,(zeros-ones)/(zeros+ones))
    def exact(self,t=np.pi/2):
        a=np.sin(t)**self.r*np.prod(self.z,axis=1).mean()
        return law(self.u,self.c,a)
