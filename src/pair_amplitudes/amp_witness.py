"""Three-site first-order witness, signed controls, and independent decoder tests."""
from itertools import combinations, product
from pathlib import Path
import json, sys
import numpy as np
import read_gate
from amp_decode import from_counts


def basis(eps,split=False):
    """Equal variable mass eps^2. Rows are (), 0, 1, 2, 01, 02, 12."""
    R=np.zeros((7,4))
    R[0]=np.sqrt(1.-eps*eps)/2.
    if split:
        R[[1,3]]=eps/np.sqrt(8.)*np.array([[1.,-1.,1.,-1.],[1.,1.,-1.,-1.]])
    else:
        R[5]=eps/2.*np.array([1.,-1.,-1.,1.])
    return R


def tv(p,q):
    return float(np.abs(p-q).sum()/2.)


def H(p,q):
    return float(np.linalg.norm(np.sqrt(p)-np.sqrt(q))/np.sqrt(2.))


def test_decoder():
    """One-shot, streamed, random, invalid, and wider than a machine word."""
    rng=np.random.default_rng(98211)
    errors=[]
    for n in [1,2,3,4,5,8,24,78]:
        sets=[()]+[(k,) for k in range(n)]+list(combinations(range(n),2))
        k=len(sets)
        if n<24:
            V=np.linalg.qr(rng.standard_normal((k+2,k)))[0].T
            R=V*np.sqrt(rng.dirichlet(np.ones(k)))[:,None]
        else:
            R=np.zeros((k,4))
            R[[0,n,2*n,k-1]]=np.linalg.qr(rng.standard_normal((4,4)))[0]/2.
        keys=[''.join(map(str,row)) for row in rng.integers(2,size=(17,n))]
        weights=rng.integers(1,21,len(keys))
        expected=np.zeros(R.shape[1])
        for s,w in zip(keys,weights):
            v=np.array([(-1)**sum(int(s[-1-j]) for j in subset) for subset in sets])
            expected+=w*(v@R)**2
        expected/=weights.sum()
        for batch in [1,5,64]:
            q=from_counts(R,zip(keys,weights),batch=batch)
            errors.append(float(np.max(np.abs(expected-q))))
    assert max(errors)<1.e-12
    for bad in [{}, {-1:1}, {8:1}, {0:0}, {1:-1}, {'012':1}, {0:np.nan}]:
        try:
            from_counts(basis(.2),bad)
        except ValueError:
            pass
        else:
            raise AssertionError(bad)
    print('Decoder tests',len(errors),'max error',max(errors))
    return max(errors)


def run(save=False):
    err=test_decoder()
    eps=.1
    R=basis(eps)
    name='witnessamp_basis.npy'
    if save:
        np.save(name,R)
    np.testing.assert_allclose(np.load(name),R,rtol=0,atol=1.e-14)
    data={'epsilon':eps,'basis':name,'cases':{}}
    ensembles={}
    for a,b in product((1,-1),repeat=2):
        # The first sign multiplies the pair creation gate, the second
        # multiplies both angles of the second pulse.
        edges=[(i,j,t*u,t*v) for t,(i,j,u,v) in zip((a,b),read_gate.witness(1))]
        path=Path('witnessamp_'+('p' if a>0 else 'm')+('p' if b>0 else 'm')+'.qasm')
        if save:
            read_gate.write(path,np.zeros(3),edges)
        text=path.read_text()
        assert read_gate.inventory(text)==read_gate.counts(3,2)
        p=read_gate.replay(text)
        # s0*s1=b, s1*s2=a implies s0*s2=a*b with s1 uniform.
        ideal=np.zeros(8)
        for center in (-1,1):
            bits=[(1-center*t)//2 for t in (b,1,a)]
            ideal[bits[0]+2*bits[1]+4*bits[2]]=.5
        assert max(abs(p-ideal))<1.e-12
        x,XX=read_gate.moments(p)
        assert np.max(abs(x))<1.e-12
        np.testing.assert_allclose(XX[np.triu_indices(3,1)],[b,a*b,a],rtol=0,atol=1.e-12)
        q=from_counts(R,dict(enumerate(p)))
        w=np.array([1.,-1.,-1.,1.])
        pred=(1.+2.*eps*np.sqrt(1.-eps**2)*a*b*w)/4.
        np.testing.assert_allclose(q,pred,rtol=0,atol=1.e-12)
        data['cases'][path.name]=dict(probabilities=ideal.tolist(),cell_masses=pred.tolist(),
                                      XX01_02_12=[b,a*b,a],X=[0,0,0])
        ensembles[a,b]=p
        print(path.name,'outcomes',np.flatnonzero(ideal),'X02',a*b,'mass',q)
    pd=np.mean(list(ensembles.values()),axis=0)
    assert np.max(abs(pd-1./8))<1.e-12
    table=[]
    for e in [0.2,.1,.05,.025,.0125,.00625,.003125,.0015625]:
        def decode(p,old=False):
            return from_counts(basis(e,old),dict(enumerate(p)))
        qp,qm,qd=[decode(p) for p in (ensembles[1,1],ensembles[-1,1],pd)]
        split=decode(ensembles[1,1],True)
        assert max(abs(qd-.25))<1.e-12
        v=tv(qp,qd)
        v0=tv(split,qd)
        h=H(qp,qm)
        np.testing.assert_allclose([v,v0,h],[e*np.sqrt(1.-e*e),.5*e*e,np.sqrt(2.)*e],atol=1.e-12,rtol=0.)
        table.append(dict(epsilon=e,TV_pair=v,TV_split=v0,H_plus_minus=h))
    print('epsilon   TV_pair_vs_dephased   TV_split_vs_dephased   H_plus_minus')
    for r in table:
        print(' '.join(f'{v:.12g}' for v in r.values()))
    data.update(scaling=table,dephased_joint=(np.ones(8)/8).tolist(),dephased_masses=[.25]*4)
    if save:
        Path('witnessamp.json').write_text(json.dumps(data,indent=2)+'\n')
    ref=json.loads(Path('witnessamp.json').read_text())
    assert data['cases'].keys()==ref['cases'].keys()
    for k,z in data['cases'].items():
        for key,v in z.items():
            np.testing.assert_allclose(v,ref['cases'][k][key],rtol=0.,atol=1.e-12)
    for r,s in zip(table,ref['scaling'],strict=True):
        for key,v in r.items():
            assert abs(v-s[key])<1.e-12


if __name__=='__main__':
    run('--save' in sys.argv)
