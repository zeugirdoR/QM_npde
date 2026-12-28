"""Independent replication with growing permutations. Disjoint from fixed-size tests."""
from pathlib import Path
import sys,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import many,study,truth,trials,hierarchy as hh
from functools import lru_cache
BASE=2047512609
@lru_cache(None)
def options():return study.read('cycle_config.json')
def run(task):
    i,n,off=task;name,d,b=trials.CASES[i];g=many.Grid(d,b);out=[]
    opt=options();u,sg=opt['coherent'];k=b*(d//2);L=hh.order(g)
    for j in range(off,off+4):
        seed=BASE+i*1_000_000+n+j*163
        X,W=trials.sample(name,g,n,seed)
        q,old=trials.methods(X,g);p=q['gradient']
        q['three']=q.pop('coherent');q['combo3']=q.pop('combined')
        del q['tangent']
        q['combined']=hh.classical(p,k,L,*opt['combined'])
        for nm,mode in [('coherent','none'),('block','block'),('all','all')]:q[nm]=hh.law(p,k,L,u,sg,mode)
        q['reverse']=hh.law(p,k,L,u,-sg)
        assert np.max(abs(q['block']-.5*(q['coherent']+q['reverse'])))<1e-12
        a,F,G,mu=hh.terms(p,k,L)
        # Independent finite law via singular values.
        M=np.sqrt(p).reshape(-1,1<<k)
        U,S,V=np.linalg.svd(M,full_matrices=False)
        z=(U@(np.diag(S**(2*L-1)))@V)-sum(S**(2*L))*M
        classical=p+u**4*a+2*sg*(1-u)*u**2*(1-3*u)*(M*z).ravel()
        diff=float(abs(q['coherent']-classical).max());assert diff<1e-11
        assert all(y.min()>=-1e-15 and abs(y.sum()-1)<1.e-10 for y in q.values())
        r,r99=trials.numerical_rank(F.reshape(-1,1<<k))
        info=dict(rank=r,rank99=r99,mu=mu,norm1=float(abs(F).sum()),contrast=float(abs(q['coherent']-q['block']).sum()*.5),
                  order=L,relative=float(abs(F).sum()/old['norm1']),classical_error=diff)
        w=W.mean(0);loss=lambda y:np.sqrt(np.maximum(0.,1.-np.sqrt(np.maximum(y,0.))@w))
        res={k1:float(loss(y)) for k1,y in q.items()}
        qr=lambda y:np.sqrt(np.maximum(0.,1.-W@np.sqrt(np.maximum(y,0.))))
        quad={key:(qr(q['coherent'])-qr(q[key])).tolist() for key in ('block','dephased','combined','cubic','gradient','three')}
        rng=np.random.default_rng(seed+81811)
        for rate in trials.RATES:
            N=g.M*rate
            for key in ('coherent','dephased'):
                counts=rng.multinomial(N,q[key],size=6)
                res[key+str(rate)]=float(loss(counts/N).mean())
        out.append(dict(case=name,n=n,seed=seed,res=res,info=info,quad=quad))
    return out
if __name__=='__main__':
    if '--read' in sys.argv:rows=study.read('cycle_results.json')
    else:
        jobs=[(i,n,j) for i in range(len(trials.CASES)) for n in truth.SIZES for j in range(0,48 if i<6 else 32,4)]
        with ProcessPoolExecutor(8) as pool:rows=[x for batch in pool.map(run,jobs) for x in batch]
    trials.report(rows)
    assert not set(x['seed'] for x in rows)&set(x['seed'] for x in study.read('trials.json'))
    if '--save' in sys.argv:Path('cycle_results.json').write_text(json.dumps(rows,separators=(',',':')))
    else:
        for r,s in zip(rows,study.read('cycle_results.json'),strict=True):
            assert r['seed']==s['seed'] and max(abs(v-s['res'][k]) for k,v in r['res'].items())<1.e-9
