"""Independent tests against the full two-register array and serialized gates."""
import numpy as np
import json,sys
from pathlib import Path
from scipy.special import xlogy
import dynamics as dy,pairchip,device,adaptive as a,general
from roots import fwht,Grid

def circuit_test(save):
    directory=Path('demo');directory.mkdir(exist_ok=True)
    cases=[];maxerr=0.
    for ex,(m,key) in enumerate([(2,'equal'),(3,'far'),(3,'rev'),(4,'far3'),(3,'beam_equal'),(4,'beam_far'),(4,'grid')]):
        rng=np.random.default_rng(106832+ex);D=1<<m
        g=None;N=512
        if key=='grid':
            g=Grid(2,2);counts=rng.multinomial(N,rng.dirichlet(np.ones(D)))
            A=counts/N-1/D;z=general.spectrum(g,A)
            kind,L,rev,pair=dy.MODES['far']
        else:
            kind,L,rev,pair=dy.MODES[key]
            rows=rng.integers(4,size=(N,m+1));u=np.arange(N)%4
            rows[:N//4,0]=(-rows[:N//4,1:].sum(1)+1)%4
            A=a.signed_summary((rows+.5)/4);z=fwht(A)/N
            if pair:z=dy.mix(z)
        S=float(np.vdot(z,z).real);p=abs(z)**2/S
        q,gain,F=dy.explicit(p,kind,L,rev)
        v=z/np.sqrt(S);psi=v[:,None]*v[None,:]*F
        ev=np.linalg.svd(psi,compute_uv=False)**2
        ent=-xlogy(ev,ev).sum()/np.log(2)
        err=0.;jobs=[]
        # Calibrated gate tests use a predetermined reference, independent of the output.
        ids=np.array([0,1,D-1]) if not g else np.array([1,2,4])
        for j,theta in enumerate([None,0.,np.pi/2]):
            name=key+('_discovery','_real','_imag')[j]
            code=pairchip.compile_pair(A,kind,L,rev,pair,None if j==0 else ids,theta,g)
            path=directory/(name+'.qasm')
            if save:path.write_text(code)
            assert code==path.read_text()
            y,state=device.simulate(code)
            assert all(i>>(2*m+int(j>0))==0 for i in state)
            if j:
                ref=np.zeros(D,complex);ref[ids]=np.exp(1j*theta)/np.sqrt(len(ids))
                R=ref[:,None]*v[None,:]
                expected=(abs(np.vstack((psi+R,psi-R)))**2).sum(axis=1)/4
                assert np.max(abs(expected-dy.phase_law(q,z*gain,S,ids,theta).ravel()))<1e-11
            else:expected=q
            err=max(err,max(abs(y-expected)))
            jobs.append(dict(name=name,ideal=expected.tolist(),**pairchip.gatecounts(code)))
        maxerr=max(maxerr,err)
        print(key,'TV',abs(p-q).sum()/2,'entropy',ent,'gate error',err,'widest',jobs[-1]['wires'],flush=True)
        cases.append(dict(key=key,A=np.c_[A.real,A.imag].tolist(),reference=ids.tolist(),probability_error=err,entropy=ent,jobs=jobs))
    assert maxerr<1e-10
    if save:(directory/'gates.json').write_text(json.dumps(cases,indent=1))
    else:
        z=json.loads((directory/'gates.json').read_text())
        assert len(z)==len(cases)
        for x,y in zip(z,cases):
            for a1,b1 in zip(x['jobs'],y['jobs']):assert np.allclose(a1['ideal'],b1['ideal'],atol=1e-11)
    print(3*len(cases),'gate programs, largest discrepancy',maxerr)
def test():
    rng=np.random.default_rng(810770)
    worst=0.;cases=0
    for m in [2,4,6,8,9]:
        for typ in ['uniform','diffuse','sparse']:
            p=np.ones(1<<m) if typ=='uniform' else rng.exponential(size=1<<m)
            if typ=='sparse':p[2:]=0
            p/=p.sum()
            for kind in ('equal','far'):
                for L in [1,2,3,6]:
                    for rev in [False,True]:
                        q,g,F=dy.explicit(p,kind,L,rev)
                        u,v,A,B=dy.compressed(p,kind,L,rev,True)
                        idx=np.arange(len(p));K=dy.phase(len(p),kind)[idx[:,None]^idx[None,:]]
                        run=sum(K**t*(x[:,None]+y[None,:]) for t,(x,y) in enumerate(zip(A,B)))
                        worst=max(worst,max(abs(q-u)),max(abs(g-v)),np.max(abs(run-F)))
                        assert np.max(q-(1+2*L)**2*p)<1e-10
                        cases+=1
    print(cases,'full state tests, largest discrepancy across F, probabilities and gain',worst)
    assert worst<1e-9
    p=np.array([.8,.2]);q,g,F=dy.explicit(p,'equal',1)
    print('analytic witness p, q, gain',p,q,g);assert np.allclose(q,[.032,.968])
    for m in (2,5,9):
        p=np.full(1<<m,1/2**m);q,g,F=dy.explicit(p,'far',1)
        w=np.linalg.svd(F/(1<<m),compute_uv=False)**2
        print('uniform Hamming entropy',m,-sum(xlogy(w,w))/np.log(2),'rank',np.linalg.matrix_rank(F))
        assert np.allclose(q,p)
if __name__=='__main__':test();circuit_test('--save' in sys.argv)
