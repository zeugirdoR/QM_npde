"""Ready-to-fit estimators. Numerical settings frozen before the fresh evaluations."""
import numpy as np
from dataclasses import dataclass
import rewrite as r, cubic, depth, rewrite_gate
ANGLE={'coherent':(-.7,.8),'dephased':(.8,.8),'independent':(.7,.5),'shrink':(.4375,.5)}
@dataclass
class Fit:
    fit:r.Fitted
    laps:int
    def config(self,mode):
        if mode not in ('coherent','matched','dephased','reverse','independent','flip','shrink'):
            raise ValueError('Unknown mode')
        d=self.fit.g.d;L=d*self.laps
        key=mode if mode in ('dephased','independent','shrink') else 'coherent'
        scale=L if key=='shrink' else np.sqrt(L) if key=='dephased' else self.laps*np.sqrt(d)
        a,b=np.array(ANGLE[key])/scale
        if mode=='flip':a=-a
        return self.fit.specs(a,b,rounds=L,axis='local' if mode=='independent' else 'interact',reverse=mode=='reverse')
    def law(self,mode='coherent'):
        f=self.fit;g=f.g
        if mode=='cubic':
            if self.laps!=1:raise ValueError('The third-order formula implemented here is for one lap.')
            return cubic.approx(f,*(np.array(ANGLE['coherent'])/np.sqrt(g.d)))
        z=self.config(mode)
        if mode=='shrink':return r.shrink(g,f.s,z)
        if mode in ('dephased','matched'):
            if len(z)>min(14,g.m+3):return depth.exact_deph(f,z)
            return r.combine(r.reflect(g,f.s,z),z[0][4],z[1][4])
        return r.law(g,f.s,z)
    def qasm(self,mode='coherent'):
        if mode in ('shrink','cubic'):raise ValueError('Classical approximation only')
        f=self.fit
        return rewrite_gate.compile_circuit(f.g,f.s**2,self.config(mode),mode in ('dephased','matched'))[0]
    def from_counts(self,counts):return self.fit.from_counts(counts)
    def query(self,Q,masses=None):return self.fit.query(self.law() if masses is None else masses,Q)
def learn(X,bits,laps=1):
    if int(laps)!=laps or laps<1:raise ValueError('Use an integral lap count of at least one.')
    return Fit(r.learn(X,bits),int(laps))
