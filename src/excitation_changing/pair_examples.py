"""Create and replay all example OpenQASM 2 programs."""
from pathlib import Path
from itertools import product
import numpy as np,sys,json
import pair_gate as compiler, pair_scale as ref, excitation as ex
Z=np.eye(2);X=np.array([[1.,1.],[1.,-1.]])/np.sqrt(2)
def witness(s=1):
    return [(1,2,np.pi/4,0.),(0,1,0.,np.pi/2),(0,2,s*np.pi/4,0.)]
def main():
    details={}
    def record(name,basis,alpha,edges):
        text=compiler.compile_qasm(basis,alpha,edges);path=Path(name+'.qasm')
        if '--save' in sys.argv:path.write_text(text)
        else:text=path.read_text()
        inv=compiler.inventory(text);D=basis.shape[1]
        assert inv==compiler.counts(D.bit_length()-1,len(alpha),len(edges))
        y=compiler.replay(text);q=(abs(y)**2).sum(axis=1)
        v=ref.evolve(alpha,edges);target=ex.decode(basis,ref.bloch(v))
        err=float(max(abs(target-q)));assert err<1.e-11
        details[name]=dict(inventory=inv,probabilities=target.tolist(),replay_error=err)
        print(name,inv['width'],'qubits',inv['cx'],'CX',target[0],err)
        return q
    al=np.zeros(3)
    for key,sign in [('constructive',1),('destructive',-1)]:
        q=record('pair_'+key,Z,al,witness(sign))
        assert abs(q[1]-(1+sign)/2)<1.e-12
    all_q=[]
    for signs in product([-1,1],repeat=3):
        label=''.join('p' if s==1 else 'm' for s in signs)
        edges=[(i,j,s*a,s*b) for s,(i,j,a,b) in zip(signs,witness())]
        all_q.append(record('dephase_'+label,Z,al,edges))
    assert max(abs(np.mean(all_q,0)-.5))<1.e-12
    q=record('pair_reordered',Z,al,[witness()[j] for j in (1,0,2)])
    assert abs(q[0]-.75)<1.e-12
    for d,b in [(2,2),(6,2)]:
        fit=ex.fit(np.random.default_rng(2026+d).beta(2.,3.,size=(4096,d)),b)
        policy=('scale',2.,-.7);edges=ex.edges(fit.alpha,policy)
        prefix='fit_'+str(d)+'d_'
        if d==2:
            q=record(prefix+'addresses',fit.basis,fit.alpha,edges)
            record(prefix+'exchange',fit.basis,fit.alpha,ex.edges(fit.alpha,('scale',0.,-.7)))
        px=record(prefix+'X',X,fit.alpha,edges);pz=record(prefix+'Z',Z,fit.alpha,edges)
        rebuilt=ex.decode(fit.basis,np.array([2*px[0]-1,2*pz[0]-1]))
        assert max(abs(rebuilt-fit.law(policy)))<1.e-11
        if d==2:assert max(abs(q-rebuilt))<1.e-11
        fname=Path(prefix+'basis.npy')
        if '--save' in sys.argv:np.save(fname,fit.basis)
        else:np.testing.assert_allclose(np.load(fname),fit.basis,atol=1.e-10)
    if '--save' in sys.argv:Path('pair_examples.json').write_text(json.dumps(details,indent=2))
    else:
        saved=json.loads(Path('pair_examples.json').read_text())
        for key,t in details.items():np.testing.assert_allclose(t['probabilities'],saved[key]['probabilities'],atol=1.e-10)
if __name__=='__main__':main()
