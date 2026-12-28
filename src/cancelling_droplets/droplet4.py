"""Public interface. Imported without reading any benchmark files."""
from dataclasses import dataclass
import numpy as np, fourth as m, fast_gate, eighth, rewrite_gate
T=.525;U=.6;P=.025
def setting(mode):
    if mode=='strict':return T,'strict','none'
    if mode=='short':return U,'short','none'
    if mode=='eighth':return T,'strict','none'
    if mode=='matched':return T,'strict','all'
    if mode=='block':return T,'strict','block'
    if mode=='dephased':return float(np.arccos((1.-2*P)**.25)),'strict','all'
    if mode=='block_tuned':return float(np.arcsin(P**.25)),'strict','block'
    if mode=='short_tuned':return float(2*np.arcsin(np.sqrt(P))),'short','all'
    raise ValueError('Unknown circuit setting')
@dataclass
class Droplet:
    f:m.Fit
    def law(self,mode='strict'):
        f=self.f
        if mode=='proxy':return f.proxy(.02)
        if mode=='shortproxy':return m.normalize_positive(f.s**2+.06*m.short4(f))
        if mode=='poly8':return m.normalize_positive(f.s**2+.015*eighth.response(f))
        t,kind,record=setting(mode)
        if mode=='eighth':return eighth.even(f,t)
        if record=='block':return m.deph_law(m.reflection_table(f),np.sin(t)**4)
        if record=='all':return f.dephased(t,kind)
        return f.law(t,kind)
    def programs(self,mode='strict'):
        """Return a list of (preassigned shot probability, QASM program). All outcomes count."""
        t,kind,record=setting(mode)
        if kind=='short':return [(1.,self.f.qasm(t,'short',dephase=(record=='all')))]
        if mode=='eighth':return [(.5,fast_gate.compile_circuit(self.f,t,orient=o)[0]) for o in [1,-1]]
        return [(1.,fast_gate.compile_circuit(self.f,t,record=record)[0])]
    def from_counts(self,counts):return self.f.from_counts(counts)
    def query(self,X,masses=None):return self.f.query(X,self.law() if masses is None else masses)
def fit(X,bits):return Droplet(m.learn(X,bits))
