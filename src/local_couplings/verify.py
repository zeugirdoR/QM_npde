from pathlib import Path
from collections import Counter
import json,numpy as np
from scipy.linalg import expm
import local,circuit,mps,interpret,truth
from roots import Grid
def run():
    rng=np.random.default_rng(7356)
    errors=[];errs=[];cond=[];ust=[];native=[];fixed=[];aerr=[]
    for g in (Grid(2,1),Grid(2,2),Grid(3,2),Grid(2,4),Grid(4,3)):
        for j in range(4):
            ids=rng.integers(0,g.M,3*g.M+313)
            F=local.models(ids,g.M)
            e=local.unrestricted(F)
            val,z=local.action(F,e)
            v=z@F;fixed.append(np.max(abs(e-v/np.linalg.norm(v))))
            for _ in range(10):
                assert local.action(F,rng.dirichlet(np.ones(g.M))**.5)[0]>=val-1.e-10
            k,q,seq,tr=local.solve(g,ids,4)
            assert max(np.diff(tr))<2.e-10 and tr[-1]>=val-1.e-10
            amp=local.forward(g,seq)
            cores=mps.tensors(seq);exact=mps.state(cores)
            errs.append(np.max(abs(exact-amp)))
            R=mps.right_env(cores)
            for _ in range(12):
                x,pr=mps.sample_path(cores,R,rng);cond.append(abs(pr-q[x]))
            p,vec=interpret.simulate(circuit.export(g,seq))
            errors.append(max(abs(q-p)))
            aerr.append(np.max(abs(vec.reshape(-1,2)-amp)))
            if local.NATIVE:
                local.NATIVE=False
                _,q1,_,tr1=local.solve(g,ids,4)
                local.NATIVE=True
                native.append(max(abs(q-q1)))
    print('Tests',len(errors),'max gate probability error',max(errors),'max amplitude error',max(aerr))
    print('Max MPS amplitude and conditional path probability error',max(errs),max(cond))
    print('Unrestricted optimum maximum stationarity residual',max(fixed))
    if native:print('Four-sweep native versus NumPy, maximum probability difference',max(native))
    assert max(errors+errs+cond+fixed+aerr)<1.e-10
    # Complex angle formula, including the sign for exp(-i angle P).
    X=np.array([[0.,1.],[1.,0.]]);Z=np.diag([1.,-1.]);Y=1j*X@Z
    for P in (np.kron(X,X),np.kron(Z,Z),np.kron(Y,np.eye(2))):
        for _ in range(20):
            B,C=rng.normal(size=(2,4,3))+1j*rng.normal(size=(2,4,3))
            a=np.vdot(C,B).real;b=np.vdot(C,P@B).imag
            angle=np.arctan2(b,a)
            ust.append(abs(np.vdot(C,expm(-1j*angle*P)@B).real-np.hypot(a,b)))
    print('Pauli angle optimum residual, 60 tests',max(ust));assert max(ust)<1.e-11
    # Arbitrary pulses at a scale far beyond the 4096-cell benchmark.
    # No training or state-vector allocation for this separate simulation test.
    m=64;seq=[]
    for j in list(range(m))+list(range(m-2,-1,-1)):
        G,_=np.linalg.qr(rng.normal(size=(4,4)))
        if np.linalg.det(G)<0:G[:,-1]*=-1
        seq.append((j,G))
    cores=mps.tensors(seq);R=mps.right_env(cores)
    draws=[mps.sample_path(cores,R,rng) for _ in range(256)]
    print('Random 64-signal + one memory sampling test, max bond',max(max(x.shape) for x in cores),
          'norm',np.trace(R[0]),'distinct outcomes',len(set(x for x,p in draws)))
    for name,g,N,seed in [('ridge',Grid(2,4),4096,238004096),('mixture',Grid(4,3),4096,240004096)]:
        X=truth.data('curve' if name=='ridge' else name,g,N,seed)
        p,seq,info=local.fit(g,X,meta=True)
        ops=circuit.compile_gates(g,seq)
        lines=circuit.export(g,seq)
        y,v=interpret.simulate(lines)
        assert max(abs(y-p))<1.e-11
        Path(name+'.qasm').write_text('\n'.join(lines)+'\n')
        print(name,'width',g.m+1,'gates',Counter(k for k,a,w in ops),'sweeps',info['stop'],'error',max(abs(y-p)))
        Path(name+'_fit.json').write_text(json.dumps(dict(seed=seed,N=N,p=p.tolist(),gates=[(j,G.tolist()) for j,G in seq],**info),indent=1))
if __name__=='__main__':run()
