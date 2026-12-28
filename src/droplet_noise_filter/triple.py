"""Optional three-address readout retaining all physical outcomes."""
import numpy as np,chip,echo_gate,estimator,truth,device
from roots import Grid
from pathlib import Path
def qasm(f,mode='coherent'):
    m=f.grid.m;w=list(range(m))
    seq=chip.load(w,f.p)+[('h',j) for j in w]
    seq+=[('cx',j,k+j) for k in (m,2*m) for j in w]
    turns=[]
    for i,h in enumerate(f.shifts):
        turns+=echo_gate._pulse(h|(h<<m)|(h<<(2*m)),3*m+i,np.pi if mode=='retuned' else np.pi/2)
    seq+=turns
    if mode in ('dephased','retuned'):
        seq+=[('cx',3*m+i,3*m+len(f.shifts)+i) for i in range(len(f.shifts))]
    seq+=turns+[('h',j) for j in range(3*m)]
    return chip.export(seq,3*m)
def main():
    g=Grid(2,2)
    f=estimator.learn(truth.data('chain',g,1024,537127),2)
    print('masks',f.shifts)
    assert f.shifts
    for mode in ('coherent','dephased','retuned'):
        text=qasm(f,mode);Path('triple_'+mode+'.qasm').write_text(text)
        y,_=device.simulate(text);j=np.arange(len(y));labels=(j^(j>>g.m)^(j>>(2*g.m)))&(g.M-1)
        p=np.bincount(labels,weights=y)
        diffs=[max(abs(y-f.law(mode)[labels]/g.M**2)),max(abs(p-f.law(mode)))]
        print(mode,text.splitlines()[2],'gates',len(text.splitlines())-4-3*g.m,'full / XOR error',diffs)
        assert max(diffs)<1.e-12
if __name__=='__main__':main()
