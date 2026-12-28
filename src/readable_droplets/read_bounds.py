"""Numerical checks of the two inequalities in the research note."""
import json
import numpy as np
from pathlib import Path
from itertools import product
def H(p,q):
    return np.linalg.norm(np.sqrt(p)-np.sqrt(q))/np.sqrt(2.)
def check():
    rows=json.loads(Path('read_results.json').read_text())
    for r in rows:
        m=r['info']['mass']
        assert r['info']['single'] <= m+1.e-12
        for k in (2,4,8):
            assert r['info']['mps'+str(k)] <= min(1,2*np.sqrt(m))*r['info']['bound'+str(k)]+1.e-11
    wide=json.loads(Path('refined.json').read_text())
    assert all(abs(r['info']['density_bound']-r['info']['bound80']*min(1.,2*np.sqrt(r['info']['mass'])))<1.e-12 for r in wide)
    print(len(rows),'actual TV comparisons and',3*len(rows),'MPS comparisons pass')
    print('Max bound on',len(wide),'wide fits',max(r['info']['density_bound'] for r in wide))
    rng=np.random.default_rng(8675309)
    ratios=[]; tvs=[]
    for n in range(2,9):
        signs=np.array(list(product((-1.,1.),repeat=n)))
        for b in (1.e-7,1.e-4,.01,.1,.25,.6,.99):
            for _ in range(24):
                u=np.linalg.qr(rng.normal(size=(24,n+1)))[0].T
                v=u[1:]*np.sqrt(rng.dirichlet(np.ones(n))*b)[:,None]
                r0=u[0]*np.sqrt(1-b)
                K=(r0+signs@v)**2
                assert max(abs(K.sum(1)-1))<1.e-12
                p,q=rng.dirichlet(np.full(len(signs),.2),size=2)
                x=p@signs
                independent=(r0+x@v)**2+(1-x*x)@(v*v)
                tv=.5*np.sum(abs(p@K-independent))
                residual=(1-x*x)@(v*v).sum(1)
                assert tv<=residual+1.e-12 and residual<=b+1.e-12
                tvs.append(tv/residual)
                ratios.append(H(p@K,q@K)/(H(p,q)*min(1.,2*np.sqrt(b))))
    print(len(ratios),'synthetic trials. Largest fraction of TV and H bounds',max(tvs),max(ratios))
    assert max(ratios)<1+1.e-10
if __name__=='__main__':check()
