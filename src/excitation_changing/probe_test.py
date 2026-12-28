"""Two one-qubit observables and the small-deviation classical formula."""
import json,sys
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import response, excitation as ex, pair_tune as tune, pair_test as ev,study
from experiment import H,comp,average
SHOTS=[256,4096,65536,1048576]
def dev(r):
    fit,w=tune.data(r)
    a,b=np.array([ex.schedule(fit.alpha,v) for v in tune.ROT]).T
    x=response.batch(fit.alpha,a,b)
    h=[]
    for i in range(0,len(x),192):
        q=ex.decode(fit.basis,x[i:i+192])
        h.append(np.sqrt(np.maximum(0.,1.-np.sqrt(q)@w)))
    return np.concatenate(h)
def observations(xz,n,rng,reps=1):
    k=n//2
    # Equal number of shots in X and Z, including all ± outcomes.
    v=2*rng.binomial(k,np.clip((1+xz)/2,0,1),size=(reps,2))/k-1.
    return v/np.maximum(1.,np.linalg.norm(v,axis=1,keepdims=True))
def test(args):
    r,cfg=args
    f,w=tune.data(r);net=ev.policy()['net'];alpha=f.alpha;a,b=ex.schedule(alpha,net)
    x=ex.exact(alpha,a,b)[0][0];u=response.second(alpha,a,b)
    v=response.second(alpha,*ex.schedule(alpha,cfg))
    d=ex.single_local(alpha,*ex.schedule(alpha,ev.policy()['deph']),True)
    q=lambda z:ex.decode(f.basis,z)
    h=lambda z:np.sqrt(np.maximum(0.,1.-np.sqrt(q(z))@w))
    scores={k:r['res'][k] for k in ('net','deph','exchange','prod','quad','dual')}
    assert abs(scores['net']-h(x))<1e-9
    scores.update(response=float(h(u)),tuned=float(h(v)))
    rng=np.random.default_rng(r['seed']+917561)
    for n in SHOTS:
        for k,y in [('net',x),('deph',d)]:
            scores[k+str(n)]=float(np.mean(h(observations(y,n,rng,24))))
    return dict(case=r['case'],seed=r['seed'],n=r['n'],res=scores,distance=H(q(x),q(u)),bloch=float(np.linalg.norm(x-u)))
def report(out):
    print('classical policy',out['policy'],out['dev_H'])
    for stress in [False,True]:
        w=[r for r in out['rows'] if r['case'].startswith('sign')==stress]
        print('STRESS' if stress else 'ORDINARY',len(w))
        for k in ('response','tuned','net','deph','quad'):
            print(k,average(w,k),*comp(w,'net',k))
        print('H between laws mean median max',*[f([r['distance'] for r in w]) for f in (np.mean,np.median,max)])
        for n in SHOTS:
            c='net'+str(n);d='deph'+str(n)
            print('shots',n,average(w,c),average(w,d),study.interval(w,c,d))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('probe_results.json'));sys.exit()
    with ProcessPoolExecutor(7) as pool:
        s=np.mean(list(pool.map(dev,study.read('development.json')[::6])),0)
        cfg=tune.ROT[int(np.argmin(s))]
        rows=list(pool.map(test,[(r,cfg) for r in study.read('pair_results.json')],chunksize=3))
    result=dict(policy=cfg,dev_H=float(min(s)),grid=s.tolist(),rows=rows)
    report(result)
    if '--save' in sys.argv:Path('probe_results.json').write_text(json.dumps(result,separators=(',',':')))
    else:
        old=study.read('probe_results.json');assert list(cfg)==old['policy']
        for r,v in zip(rows,old['rows'],strict=True):
            assert r['seed']==v['seed'] and max(abs(a-v['res'][k]) for k,a in r['res'].items())<2.e-9
