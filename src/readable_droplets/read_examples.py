"""Generate and independently replay programs with full logical X readout."""
import numpy as np,json,sys
from pathlib import Path
from itertools import product
import readable as rd,read_gate as gate,decode,pairwise,read_test as ev,turns,study
def save_basis(key,R):
    path=Path(key+'_basis.npy')
    if '--save' in sys.argv:np.save(path,R)
    else:np.testing.assert_allclose(R,np.load(path),atol=1e-12)
def run():
    results={}
    def record(name,alpha,edges,R,key):
        path=Path(name+'.qasm')
        if '--save' in sys.argv:gate.write(path,alpha,edges)
        text=path.read_text()
        p=gate.replay(text);cost=gate.inventory(text)
        assert cost==gate.counts(len(alpha),len(edges))
        state=rd.pair_scale.evolve(alpha,edges)
        ref=turns.walsh(state)**2;err=max(abs(ref-p))
        q=decode.from_counts(R,{i:v for i,v in enumerate(p)})
        x,C=gate.moments(ref);B=np.eye(len(R));B[0,1:]=B[1:,0]=x;B[1:,1:]=C
        assert err<1e-11 and max(abs(q-(R*(B@R)).sum(0)))<1e-11
        info=dict(inventory=cost,basis=key+'_basis.npy',max_replay_error=float(err),
            output_probabilities=p.tolist(),density_masses=q.tolist(),alpha=alpha.tolist(),edges=edges)
        results[name]=info
        print(name,cost['width'],cost['cx'],'max discrepancy',err,'cell 0',q[0])
        return q
    R=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]])/4
    save_basis('witness',R)
    for s,name,target in [(1,'plus',[.625,.125,.125,.125]),(-1,'minus',[.125,.125,.125,.625])]:
        q=record('pair_'+name,np.zeros(3),gate.witness(s),R,'witness')
        np.testing.assert_allclose(q,target,atol=1e-12)
    avg=[]
    for signs in product([-1,1],repeat=2):
        edges=[(i,j,t*a,t*b) for t,(i,j,a,b) in zip(signs,gate.witness())]
        avg.append(record('mix_'+''.join('p' if t==1 else 'm' for t in signs),np.zeros(3),edges,R,'witness'))
    assert np.max(abs(np.mean(avg,0)-.25))<1e-12
    cfg=ev.policy()
    for d,b in ((2,2),(4,3),(6,2)):
        g=rd.Grid(d,b)
        X=np.random.default_rng(82516+d).beta(2,3,size=(4096,d))
        src=turns.source(g,X);f=rd.encode(g,src)
        z='fit_'+str(d)+'d';save_basis(z,f.R)
        q=record(z+'_full',*f.circuit(cfg['net']),f.R,z)
        assert max(abs(q-f.law(cfg['net'])))<1.e-11
        extra=study.read('pairwise.json')['extra']['net']
        args=pairwise.circuit(f,pairwise.drives(f,src[3]),cfg['net'],extra)
        record(z+'_adaptive',*args,f.R,z)
        record(z+'_exchange',*f.circuit(cfg['exchange']),f.R,z)
    if '--save' in sys.argv:Path('read_examples.json').write_text(json.dumps(results,separators=(',',':')))
    else:
        ref=study.read('read_examples.json')
        for k,v in results.items():np.testing.assert_allclose(v['density_masses'],ref[k]['density_masses'],atol=1.e-10)
if __name__=='__main__':run()
