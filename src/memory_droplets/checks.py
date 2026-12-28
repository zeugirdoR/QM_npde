"""Gate-level tests, entanglement checks and seed/calibration integrity."""
from pathlib import Path
import numpy as np, sys, json
import population as m, truth, study as sc, device, chip, memory_gate, pair_gate, growth, tune
from settings import A,T,AD,TD,SHARED,SHRINK,INDEPENDENT
from roots import Grid
from collections import Counter
def negative(f):
    # Entanglement just before the read, no conditioning on the address.
    V=m.writes(f.M,f.a);u=m.sweep(f.M,f.t,'Z')@m.sweep(f.M,f.t,'X')@V[:,:,0].T
    z=np.bincount(f.labels,weights=f.c**2,minlength=len(u))
    rho=(u*z)@u.T
    N=len(u)//2
    pt=rho.reshape(N,2,N,2).transpose(0,3,2,1).reshape(rho.shape)
    return float(-np.linalg.eigvalsh(pt).clip(max=0).sum())
def gate_example(save):
    g=Grid(4,1);seed=896630;n=100
    X=truth.data('mixture',g,n,seed);fit=m.learn(X,g.bits);z=growth.pair_tags(fit)
    h=growth.add_pairs(fit,z,3);cases={}
    record=dict(dataset='mixture',seed=seed,n=n,d=g.d,bits=g.bits,p=fit.p.tolist(),tags=fit.labels.tolist(),
                pairs=[(i,j) for v,i,j,w in z[:3]],pair_tags=h.labels.tolist(),settings=[A,T],cases=cases)
    for kind,f in [('variable',fit),('pair',h)]:
        print(kind,'negative',negative(f))
        for rev in [False,True]:
            for dep in [False,True]:
                tag=kind+('_reverse' if rev else '_forward')+('_dephased' if dep else '_coherent')
                ref=f.exact(rev,dep)
                ops=pair_gate.pair_ops(fit,z,h.M,A,T,rev,dep) if kind=='pair' else memory_gate.optimized_ops(f.p,f.labels,f.M,A,T,rev,dep)
                text=chip.export(ops,g.m)
                file=Path(tag+'.qasm')
                if save:file.write_text(text)
                assert file.read_text()==text
                p,v=device.simulate(text)
                p0,v0=device.simulate(f.circuit(rev,dep)[0])
                err=max(np.max(abs(p-ref)),np.max(abs(p-p0)),max(abs(v.get(k,0)-v0.get(k,0)) for k in set(v)|set(v0)))
                assert err<5.e-12
                # Sum over all y explicitly to verify the rejection-free factorization.
                J=m.branches(f.M,A,T,rev,dep)
                y=f.c**2@(J[f.labels]**2)
                amp=m.tr.walsh(J[f.labels].T.copy()*f.c)
                assert np.max(abs(y-np.sum(amp**2,axis=1)))<1e-12
                assert np.max(abs((amp**2).sum(0)-ref))<1e-12
                assert np.max(abs(m.compact(f,J@J.T)-ref))<1e-12
                assert m.sample(f,np.random.default_rng(1122),100,rev,dep).shape==(100,)
                stats=Counter(o[0] for o in ops)
                cx=3*g.M-2+4*f.M*(g.B**(1 if kind=='variable' else 2))+4*f.M+dep*f.M
                assert stats['cx']==cx
                cases[tag]=dict(masses=ref.tolist(),gates=dict(stats),maxerr=err)
                print(tag,stats,'max err',err)
        for alternate in ('forward_dephased','reverse_coherent'):
            q=f.exact();v=np.array(cases[kind+'_'+alternate]['masses'])
            idx=np.flatnonzero(q>v)
            print(kind,alternate,'event',idx,'rates',q[idx].sum(),v[idx].sum(),'TV',.5*sum(abs(q-v)))
    if save:Path('example.json').write_text(json.dumps(record,indent=2))
def tests():
    rows=sc.read('results.json');dev=sc.read('development.json')
    assert len({r['seed'] for r in rows})==len(rows)==576
    assert not {r['seed'] for r in rows}&{r['seed'] for r in dev}
    Y=np.load('dev.npy');assert Y.shape==(144,len(tune.trial))
    for k,a,t in [('coherent',A,T),('dephased',AD,TD),('independent',INDEPENDENT,0.),('shared',SHARED,0.),('shrink',SHRINK,0.)]:
        assert abs(Y[:,tune.trial.index((k,a,t))].mean()-min(v for v,(j,_,_) in zip(Y.mean(0),tune.trial) if j==k))<1e-12
    for M in range(2,7):
        Z=m.gram(M,A,0.)
        assert np.allclose(Z,1,atol=1e-12,rtol=0)
        assert np.max(abs(m.gram(M,A,0.,False,True)-m.independent(M,np.cos(A)**2)))<1e-12
        if M>=3:
            errors=[np.max(abs(m.gram(M,A,t)-1.+(4*t*t*np.sin(A)**2)*m.distances(M))) for t in (.01,.005,.0025)]
            assert errors[0]/errors[1]>7. and errors[1]/errors[2]>7.
            print('weak-coupling remainder',M,errors)
        G=m.gram(M,A,T)
        print('Gram',M,'rank',np.linalg.matrix_rank(G,tol=1e-10),'range',G.min(),G.max())
    for i,(name,d,bits) in enumerate(truth.CASES):
        r=rows[i*96];g=Grid(d,bits)
        X=truth.data(name,g,r['n'],r['seed']);f=m.learn(X,bits)
        assert np.max(abs(m.compact(f)-f.exact()))<1e-12
        assert abs(f.from_counts({'0':7,1:2}).sum()-1.)<1e-14
    print('seed, Gram, readout, parameter and control checks passed')
if __name__=='__main__':
    tests();gate_example('--save' in sys.argv)
