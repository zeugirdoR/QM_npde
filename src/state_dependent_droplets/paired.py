"""Matched logical gate controls for the seven-wire high-contrast example."""
import numpy as np
from pathlib import Path
from roots import Grid
import live as l,device
from base import phase0,inverse
from router_gates import prepare,router_vector,increment,gatecounts
from pair_gates import decode,_reflection
from chip import export

def code(s,b,frozen,eta=1.):
    U,V=[0,1],[2,3];work=4
    def phase(x):return phase0(U+V,x,work)
    def loader(v):return prepare(U,v)+prepare(V,s)
    init=loader(s)
    def pulse(ref,v):
        A=loader(v)
        minus=inverse(ref)+phase(-np.pi/2)+ref
        flip=inverse(ref)+phase(np.pi)+ref
        gates=[]
        for h,w in l.shifts(Grid(2,1)):
            T=[('x',j) for i,t in enumerate(h) if t for j in (i,i+2)]
            kick=inverse(A)+phase(eta*w/2)+A
            gates+=inverse(T)+minus+kick+flip+inverse(kick)+minus+T
        return gates
    one=init+pulse(init,b)
    # With v=s both signed projectors in each shift are equal and cancel.
    ref=init+pulse(init,s) if frozen else one
    return export(one+pulse(ref,b)+_reflection(V,router_vector(s),work),work)
def main():
    g=Grid(2,1);s=l.norm(np.array([7.,2,5,1]));b=l.norm(np.array([2.,4,1,8]))
    result=[];previous=None
    for frozen,name in [(False,'refresh_on'),(True,'refresh_off')]:
        qasm=code(s,b,frozen);Path(name+'.qasm').write_text(qasm)
        inv=gatecounts(qasm)
        # Match every gate type and its qubit locations, ignoring the angles only.
        pattern=[(x.split('(')[0].split()[0],x.split()[1]) for x in qasm.splitlines()[4:-4]]
        if previous is not None:assert pattern==previous
        previous=pattern
        p,state=device.simulate(qasm);assert max(state)<16
        q=np.bincount(decode(g,np.arange(16)),weights=p,minlength=4)
        ref=l.law(g,s,b,frozen=frozen,eta=1.)
        assert max(abs(q-ref))<1.e-10
        result.append(q)
        print(name,inv,'total gates',sum(inv['counts'].values()),'P(c0 XOR c2)',q[1::2].sum(),'decoded law',q)
    print('Total variation',abs(result[0]-result[1]).sum()/2)
if __name__=='__main__':main()
