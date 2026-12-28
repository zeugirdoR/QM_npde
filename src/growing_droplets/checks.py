"""Independently compare logical-domain states, serialized gates, sampling and variational updates."""
from collections import Counter
import json,sys
from pathlib import Path
from math import sqrt
import numpy as np
from roots import Grid
from matrix.mps import simulate,evolve,sample
import local,interpret,circuit,truth,bench
def run():
    rng=np.random.default_rng(68903);err=[];aerr=[];merr=[];res=[]
    for g in (Grid(2,1),Grid(2,2),Grid(3,2),Grid(2,4),Grid(4,3),Grid(6,2)):
        for R in (1,g.d,2*g.d):
            ids=rng.integers(0,g.M,g.M+313)
            k,p,seq,tr=local.solve(g,ids,4,R)
            psi=local.forward(g,seq)
            lines=circuit.export(g,seq)
            q,v=interpret.simulate(lines)
            mt,info=simulate(seq,g.m)
            err.append(max(abs(p-q)));aerr.append(max(abs(v-psi.ravel())))
            merr.append(max(abs(p-mt)))
            assert len(seq)==2*R*(g.m-1)+1 and max(np.diff(tr))<2.e-10
            assert sum(line.startswith('measure ') for line in lines)==g.m
            cnt=Counter(k for k,a,w in circuit.compile_gates(g,seq))
            assert cnt['swap']==len(seq)-1 and cnt['cx']==12*len(seq) and cnt['ry']==12*len(seq)
            if local.NATIVE:
                local.NATIVE=False
                try:
                    _,p1,_,_=local.solve(g,ids,4,R);res.append(float(np.max(abs(p-p1))))
                finally:local.NATIVE=True
    print('Checks',len(err),'max gate probability error',max(err),'max joint amplitude error',max(aerr))
    print('Max MPS probability error vs logical',max(merr))
    if res:print('Max four-sweep NumPy vs native fit probability difference',max(res))
    assert max(err+aerr+merr)<1.e-10
    # Serialized QASM emulates every validation and output job. Same RNG tape.
    seed=481004096
    X=truth.data('curve',Grid(2,4),4096,seed)
    g=Grid(2,4)
    samples=np.random.default_rng(seed+351)
    def callback(text,shots):
        prob,_=interpret.simulate(text.splitlines())
        return samples.multinomial(shots,prob/prob.sum())
    p,seq,k,tr,log,q=bench.train(g,X,submit=callback)
    a,_,j,_,rec,_=bench.train(g,X,sampled=np.random.default_rng(seed+351))
    delta=max(max(abs(x-y)) for x,y in zip(log,rec))
    print('Raw replay',len(log),'jobs',sum(int(r.sum()) for r in log),'outcomes, selected sweep',k,'count error',delta)
    assert len(log)==len(rec)==8 and delta==0 and k==j
    Path('counts.json').write_text(json.dumps([v.tolist() for v in log]))
    Path('ridge_9q.qasm').write_text('\n'.join(circuit.export(g,seq))+'\n')
    try:bench.train(g,X,submit=lambda code,S:np.zeros(g.M,dtype=int))
    except ValueError:pass
    else:raise AssertionError('Invalid shot total accepted')
    # Export ideal-probability fits at two measured dimensions.
    with np.load('gates.npz') as data:
        for name,d,b,key in [('mixture',4,3,483004096),('joint',6,2,484004096)]:
            g=Grid(d,b)
            seq=list(zip(local.route(g.m,g.d),data[str(key)]))
            lines=circuit.export(g,seq);q,v=interpret.simulate(lines)
            p=local.root(local.forward(g,seq))**2
            assert max(abs(q-p))<1.e-10
            Path(name+'_13q.qasm').write_text('\n'.join(lines)+'\n')
            print(name,'seed',key,'encounters',len(seq),'physical gates',Counter(op for op,a,bits in circuit.compile_gates(g,seq)),'max probability discrepancy',max(abs(q-p)))
if __name__=='__main__':run()
