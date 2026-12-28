"""Queryable growing-pair density, plus OpenQASM programs and all-shot decoding."""
from dataclasses import dataclass,replace
import numpy as np
from math import pi
import population as m, growth, pair_gate, chip
# Each setting is (write, sweep) for the coherent and the retuned dephased arm.
ANGLES={2:((.30,pi-.95),(.30,.75)),3:((1.,pi-1.35),(.30,pi-.40)),
        4:((.30,.55),(.30,.55)),5:((pi-.30,pi-.75),(.30,pi-.24)),
        6:((.30,.55),(.30,pi-.40))}
@dataclass
class FittedPairs:
    start:m.Memory
    channels:list
    M:int
    @property
    def pairs(self):return [(i,j) for _,i,j,_ in self.channels[:self.M]]
    def specification(self,mode='coherent'):
        if mode not in ('coherent','reverse','dephased','matched'):
            raise ValueError('Unknown memory circuit')
        a,t=ANGLES[self.M][int(mode=='dephased')]
        h=growth.add_pairs(self.start,self.channels,self.M)
        return replace(h,a=a,t=t),mode=='reverse',mode in ('dephased','matched')
    def law(self,mode='coherent'):
        h,rev,dep=self.specification(mode)
        return m.compact(h,m.gram(h.M,h.a,h.t,rev,dep))
    def from_counts(self,counts):return self.start.from_counts(counts)
    def query(self,Q,masses=None):
        return self.start.query(Q,self.law() if masses is None else masses)
    def qasm(self,mode='coherent'):
        h,rev,dep=self.specification(mode)
        ops=pair_gate.pair_ops(self.start,self.channels,self.M,h.a,h.t,rev,dep)
        return chip.export(ops,h.g.m)
def fit(X,bits,M=None):
    f=m.learn(X,bits)
    if f.M<3:raise ValueError('Use at least three variables for two distinct pairs.')
    z=growth.pair_tags(f)
    if M is None:
        M=min(len(z),6,max(2,2+int(np.floor(np.log2(len(X)/4096)))))
    if M not in ANGLES or M>len(z) or int(M)!=M:raise ValueError('Supply 2 to 6 available pairs.')
    return FittedPairs(f,z,int(M))
if __name__=='__main__':
    import timing,truth,device,study as sc
    for size,settings in timing.pair_angles().items():
        assert ANGLES[size]==(settings['coherent'],settings['dephased'])
    X=truth.data('mixture',m.Grid(4,1),100,896630)
    for size in (2,3,4):
        f=fit(X,1,M=size)
        for mode in ('coherent','dephased','matched','reverse'):
            q=f.law(mode)
            p,_=device.simulate(f.qasm(mode))
            assert max(abs(q-p))<1.e-11
    for row in sc.read('pair.json')[::48]:
        n=row['n'];d=6 if row['case']=='joint' else 4
        g=m.Grid(d,12//d);X=truth.data(row['case'],g,n,row['seed']);F=fit(X,g.bits)
        W=truth.continuous_weights(row['case'],g)
        for k in ('coherent','dephased'):
            assert abs(truth.assess(F.law(k),W)['H']-row['res'][k+'grow'])<1e-10
    print('Verified all 5 pair settings, 12 serialized examples, and both laws on 8 study inputs.')
