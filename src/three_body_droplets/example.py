"""End-to-end fitted circuit with pooled measurement and comparisons to dense propagation."""
from pathlib import Path
import numpy as np,triad as tr,tri_check as tc,compare,device,check_gates
from roots import Grid
def data():
    rng=np.random.default_rng(3802170);z=rng.choice(4,size=128,p=[.43,.07,.07,.43])
    return (((z[:,None]>>np.arange(2))&1)+rng.random((128,2)))/2
def check():
    rng=np.random.default_rng(73992);errs=[]
    for g in (Grid(1,1),Grid(1,2),Grid(2,1)):
        for i in range(6):
            s,b=[tc.unit(rng.random(g.M)) for _ in range(2)]
            if i==1:s=np.ones(g.M)/np.sqrt(g.M)
            C=tr.Circuit(g,s,b);G,Z,parts,local=tc.matrices(g,s,b)
            start=tc.tensor([s]*3)
            for t,n in [(.375,1),(-.8,1),(.43,2)]:
                p=tc.ordered(parts,start,t,n)
                core=C.core(t,n)
                q=np.einsum('ijk,ai,bj,ck->abc',core,C.basis,C.basis,C.basis,optimize=True).ravel()
                errs.append(np.max(abs(p-q)))
                assert max(abs(tc.marg(p,g.M).mean(0)-C.law(t,n)))<1.e-11
            # All one- and two-arm reduced density derivatives must match.
            step=1.e-5
            dy=(C.core(step)-C.core(-step)-compare.two_core(C,step)+compare.two_core(C,-step))/(2*step)
            assert max(np.max(abs(C.q[0]@x)) for x in tc.cut(dy,len(C.q[0])))<2.e-9
            assert max(abs((C.law(step)-C.law(-step))/(2*step)-2*s*C.tangent()))<1.e-8
    print('Dense vs compressed pulse checks',len(errs),'max state error',max(errs))
    assert max(errs)<1.e-11
def experiment():
    g=Grid(2,1);X=data();C=tr.learn(g,X);D=g.M
    def run(program,L):
        code=program.qasm();Path('three_fit.qasm').write_text(code)
        p,z=device.simulate(code)
        assert max(z)<D**3 and len(p)==D**3
        y=C.core();f=np.einsum('ijk,ai,bj,ck->abc',y,C.basis,C.basis,C.basis,optimize=True)
        err=max(abs(p-f.T.ravel()**2));assert err<1.e-10
        print('Learned circuit with 128 rows, pilot',C.s*C.s,'target root',C.b)
        print(program.wires,'wires',program.count(),'gates',program.inventory())
        print('Maximum joint law error',err)
        draws=np.random.default_rng(398314).multinomial(L,p/p.sum()).reshape((D,)*3).T
        out=np.stack([np.moveaxis(draws,k,0).reshape(D,-1).sum(1) for k in range(3)])
        print(L,'shots, counts',out)
        return out
    out=tr.fit_pooled(g,X,run,shots=131072)
    print('Ideal masses',C.law(),'pooled masses',out)
    C=tr.Circuit(g,tc.unit([7,2,5,1]),tc.unit([2,4,1,8]))
    program=C.build(1.);code=program.qasm();Path('three_stress.qasm').write_text(code)
    p,z=device.simulate(code)
    assert max(z)<D**3
    y=C.core(1.);f=np.einsum('ijk,ai,bj,ck->abc',y,C.basis,C.basis,C.basis,optimize=True)
    assert max(abs(p-f.T.ravel()**2))<1.e-10
    print('High-contrast circuit gate count',program.count(),'max joint error',max(abs(p-f.T.ravel()**2)))
    print('Three purities',np.sum(C.reduced(y)**2,(1,2)))
if __name__=='__main__':
    check();experiment()
