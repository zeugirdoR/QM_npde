"""A different cutoff per family suffices to certify each law separately."""
import numpy as np,truth,study as sc,correlation as co
from roots import Grid
from experiment import bound

def job(i):
    name,d,bits=truth.CASES[i];g=Grid(d,bits);a=truth.continuous_weights(name,g).mean(0)
    rows=sc.read('holdout.json')[i*96:i*96+96];out=[]
    assert a@a<1+1.e-10
    L=1024 if name=='blocks' else 128
    for r in rows:
        X=truth.data(name,g,r['n'],r['seed']);q=co.fit(g,X,1.)
        h=np.sqrt(1-a@np.sqrt(q));assert abs(h-r['res']['reuse'])<1.e-10
        A,C,S=bound(q,h,a,L)
        out.append(dict(case=name,n=r['n'],seed=r['seed'],cutoff=L,res=dict(h=h,A=A,C=C,support=S)))
    return out

def report(rows):
    assert len(rows)==576
    for name,d,bits in truth.CASES:
        z=[r for r in rows if r['case']==name]
        v=np.array([[r['res']['C']-r['res']['A'],r['res']['support']-r['res']['h']] for r in z])
        print(name,z[0]['cutoff'],'min C-A and min support minus h',v.min(0),'passed',sum(v.min(1)>0))
        assert v.min()>0
if __name__=='__main__':sc.run(job,range(6),'individual.json',report)
