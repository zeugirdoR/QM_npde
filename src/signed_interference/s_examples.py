"""Serialize and replay both orientations of example density fits."""
import sys,json
from pathlib import Path
from itertools import product
import numpy as np
import signed as s,s_test as ev,study,s_gates as gates,amp_decode
def run(save):
    db=study.read('s_results.json');cfg=ev.policy();out={}
    for case in ('curve','bend','joint'):
        row=next(r for r in db if r['case']==case and r['n']==4096)
        g,X,W,folds=s.data(row);rng=np.random.default_rng(row['seed']+127)
        combo=[]
        for k,v in enumerate(folds):
            f=v.f;n=f.n;stem='signed'+str(n)+'_'+str(k+1)
            R=stem+'_basis.npy'
            if save:np.save(R,f.R)
            basis=np.load(R);assert max(abs(basis-f.R).ravel())<1.e-12
            for key in ('net','reverse','matched','deph'):
                p=cfg['deph' if key=='deph' else 'net'];x=p[0]
                q0,D,a=v.params(p);randomized=key in ('deph','matched')
                if key=='reverse':a=-a
                edges=s.circuit(n,a)
                if n==4 and randomized:
                    avg=np.zeros(1<<n)
                    for signs in product([-1,1],repeat=len(a)):
                        z=[(i,j,t*b) for (i,j,b),t in zip(edges,signs)]
                        avg+=gates.replay(gates.compile_qasm(n,z,x))/2**len(edges)
                    err=max(abs(avg-s.dense(n,a,x,True)[0]))
                    print(stem,key,'64 signed programs, max joint discrepancy',err)
                    assert err<1.e-11
                actual=gates.randomized(edges,rng) if randomized else edges
                tag=stem+'_'+key+('_example' if randomized else '')
                path=Path(tag+'.qasm')
                if save:gates.write(path,n,actual,x)
                text=path.read_text()
                sign=s.pa.order(n);raw=np.zeros(len(a));raw[sign]=[b for i,j,b in actual]
                pr=gates.replay(text);expected=s.dense(n,raw,x)[0]
                err=float(abs(pr-expected).max())
                q=amp_decode.from_counts(basis,enumerate(pr))
                assert err<1.e-11 and max(abs(q-f.from_prob(expected)))<1.e-11
                if key=='net':combo.append(q)
                out[tag]=dict(case=case,seed=row['seed'],basis=R,n=n,bits=g.bits,dim=g.d,x=x,edges=edges,
                              randomized=randomized,error=err,inventory=gates.inventory(text),probabilities=pr.tolist(),masses=q.tolist())
                print(tag,gates.inventory(text),'max probability error',err)
        loss=np.sqrt(max(0,1-np.sqrt(np.mean(combo,axis=0))@W.mean(0)))
        assert abs(loss-row['res']['net'])<1.e-10
        print(case,'H',loss)
    path=Path('s_examples.json')
    if save:path.write_text(json.dumps(out,separators=(',',':')))
    for k,z in json.loads(path.read_text()).items():
        for h in ('probabilities','masses'):np.testing.assert_allclose(out[k][h],z[h],atol=1.e-11,rtol=0)
if __name__=='__main__':run('--save' in sys.argv)
