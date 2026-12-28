"""Test a permutation-symmetrized estimator on random relabelings of a fixed law."""
from mh import *
import trials,sys
from mh_test import score
def run():
    rng=np.random.default_rng(24961478059);g=Grid(8,1);D=g.M;reps=256
    laws={'sign8':trials.signlaw(4),'unequal cells':rng.dirichlet(.5*np.ones(D))}
    result=[]
    for n in [4096,65536]:
        a,t,l=policy(n)['net']
        A=(1-l)*np.eye(D)+l*kernel(g,a,t)
        r=A.trace()/D
        for name,target in laws.items():
            P=np.stack([rng.permutation(target) for _ in range(reps)])
            X=np.stack([rng.multinomial(n,p) for p in P])/n
            Q=X@A.T
            S=r*X+(1-r)*(1-X)/(D-1)
            H=score(Q,np.sqrt(P));J=score(S,np.sqrt(P))
            delta=4*(H**2-J**2)
            result.append(dict(n=n,law=name,reps=reps,return_rate=r,H_echo=H.mean(),H_perm=J.mean(),
                               delta_I=delta.mean(),paired_SE=delta.std(ddof=1)/np.sqrt(reps)))
    return result
if __name__=='__main__':
    out=run();f=Path('mh_symmetry.json')
    print(json.dumps(out,indent=2))
    if '--save' in sys.argv:f.write_text(json.dumps(out))
    else:
        for a,b in zip(out,json.loads(f.read_text()),strict=True):
            assert all(v==b[k] if isinstance(v,str) else np.isclose(v,b[k],atol=1e-11,rtol=0.) for k,v in a.items())
