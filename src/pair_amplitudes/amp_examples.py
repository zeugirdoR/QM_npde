"""Replay the actual compiled measurement using the standalone decoder."""
import sys,json
from itertools import product
from pathlib import Path
import numpy as np
import pairamp as pa, amp_test as ev, amp_tune as tune, study, read_gate, amp_decode
def run(save):
    cfg=ev.policy();rows=study.read('amp_results.json');reference={}
    for name in ('curve','bend','joint'):
        r=next(w for w in rows if w['case']==name)
        g,src,f,W=tune.data(r);stem='amp'+str(f.n)
        print(stem,'case',name,'seed',r['seed'],'active pair count',sum(f.E[f.n:]>1.e-22))
        basis=stem+'_basis.npy'
        if save:np.save(basis,f.R)
        R=np.load(basis);assert np.max(abs(R-f.R))<1.e-12
        rgen=np.random.default_rng(192579+f.n)
        for key in ('net','exchange','matched','deph'):
            pol=cfg['net' if key=='matched' else key]
            alpha,edges=f.circuit(pol)
            randomized=key in ('matched','deph')
            if randomized and f.n==4:
                avg=np.zeros(1<<f.n)
                for signs in product([-1,1],repeat=len(edges)):
                    v=[(i,j,s*a,s*b) for (i,j,a,b),s in zip(edges,signs)]
                    avg+=read_gate.replay(read_gate.compile_qasm(alpha,v))/2**len(edges)
                x=pa.local(*f.setting(pol[0],pol[1:]),'deph')[0]
                err=max(abs(avg-pa.law_signs(x)))
                print(key,'all 64 sign programs, max discrepancy',err)
                assert err<1.e-11
            out=stem+'_'+key+('_example' if randomized else '')
            if randomized:edges=read_gate.randomized(edges,rgen)
            path=Path(out+'.qasm')
            if save:read_gate.write(path,alpha,edges)
            text=path.read_text()
            p=read_gate.replay(text)
            q=amp_decode.from_counts(R,enumerate(p))
            target=pa.turns.walsh(pa.pair_scale.evolve(alpha,edges))**2
            err=max(abs(target-p))
            assert err<1.e-11 and max(abs(q-f.from_prob(target)))<1.e-11
            if not randomized:assert max(abs(q-f.law(pol)))<1.e-10
            inventory=read_gate.inventory(text)
            print(out,inventory,'max joint discrepancy',err)
            reference[out]=dict(inventory=inventory,d=g.d,bits=g.bits,case=name,seed=r['seed'],basis=basis,
                randomized=randomized,max_error=float(err),alpha=alpha.tolist(),edges=f.circuit(pol)[1],
                probabilities=p.tolist(),masses=q.tolist())
    path=Path('amp_examples.json')
    if save:path.write_text(json.dumps(reference,separators=(',',':')))
    for k,v in json.loads(path.read_text()).items():
        np.testing.assert_allclose(v['masses'],reference[k]['masses'],atol=1.e-11,rtol=0.)
        np.testing.assert_allclose(v['probabilities'],reference[k]['probabilities'],atol=1.e-11,rtol=0.)
if __name__=='__main__':run('--save' in sys.argv)
