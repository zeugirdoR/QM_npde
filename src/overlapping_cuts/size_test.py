"""Secondary test. Tune independently by training size and confirm on disjoint samples."""
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,sys
import numpy as np
import overlap as o,trials,study,truth,tune,benchmark,turns
from experiment import average,comp
BASE=2479529013
@lru_cache(None)
def policy(n):
    d=study.read('development.json')[::6]
    w=np.array([r['n']==n for r in d]);data=np.load('calibration.npz')
    assert sum(w)==48
    return {k:grid[np.argmin(np.mean(data[k][w],0))] for k,grid in tune.GRID.items()}
def job(task):
    i,n,j0=task;name,d,b=trials.CASES[i];g=o.many.Grid(d,b)
    out=[];cfg=policy(n);old=benchmark.policy()
    for j in range(j0,j0+4):
        seed=BASE+1000000*i+n+163*j
        X,W=trials.sample(name,g,n,seed);w=W.mean(0)
        src=turns.source(g,X);p=src[2];C=o.Cuts(p,o.split(d,b))
        q=dict(gradient=p,dual=turns.Features(g,src).build(1.).shrink(.30,.20),
               walk=C.walk(*cfg['walk']),fixed=C.walk(*old['walk']),phase=C.phase(cfg['phase']),
               phase_noise=C.phase_noise(cfg['phase_noise']),fixed_noise=C.phase_noise(old['phase_noise']),
               phase2=o.positive(p+cfg['phase2']**2*C.phase2()),noise2=o.positive(p+cfg['noise2']**2*o.diag_phase2(C)),
               small=o.w2(p,C.walk2(),*cfg['small']),returned=C.recorded(cfg['returned']),
               mix=o.mix(C.word_table(),*cfg['mix']))
        res={k:float(np.sqrt(max(0.,1.-np.sqrt(v)@w))) for k,v in q.items()}
        out.append(dict(n=n,case=name,seed=seed,res=res))
    return out
def report(rows):
    seeds={r['seed'] for r in rows}
    assert len(seeds)==len(rows)==768 and not seeds&(set(study.read('prior_seeds.json'))|{r['seed'] for r in study.read('results.json')})
    for n in truth.SIZES:print(n,policy(n))
    for stress in (False,True):
        w=[r for r in rows if r['case'].startswith('sign')==stress]
        print('stress' if stress else 'ordinary',len(w),'mean and walk difference')
        for k in w[0]['res']:print(k,'%.11f'%average(w,k),*comp(w,'walk',k))
        for key,base in [('phase_noise','noise2'),('phase','phase2'),('phase_noise','fixed_noise')]:
            print(key,'minus',base,*comp(w,key,base))
        for n in truth.SIZES:
            z=[r for r in w if r['n']==n];print('n',n,*[round(average(z,k),10) for k in ['gradient','fixed','walk','small','phase_noise','noise2','dual']])
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('size_results.json'));sys.exit()
    jobs=[(i,n,j) for i in range(len(trials.CASES)) for n in truth.SIZES for j in range(0,48 if i<6 else 32,4)]
    with ProcessPoolExecutor(8) as pool:rows=[r for group in pool.map(job,jobs) for r in group]
    report(rows)
    if '--save' in sys.argv:
        Path('size_results.json').write_text(json.dumps(rows,separators=(',',':')))
        Path('by_size.json').write_text(json.dumps({n:policy(n) for n in truth.SIZES},indent=2))
    else:
        for r,z in zip(rows,study.read('size_results.json'),strict=True):
            assert r['seed']==z['seed'] and max(abs(v-z['res'][k]) for k,v in r['res'].items())<2.e-9
