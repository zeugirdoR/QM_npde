"""Independent increase of the tensor bond on the largest fitted circuits."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys,json,time
import numpy as np
import multisite,study,trials,turns,excitation as ex,pair_mps,pair_test as ev
from experiment import comp,average,H
def job(row):
    g=ex.Grid(12,1)
    X,W=trials.sample(row['case'],g,row['n'],row['seed'])
    f=multisite.encode(g,turns.source(g,X));edges=ex.edges(f.alpha,ev.policy()['net'])
    def run(chi):
        t=time.perf_counter()
        r,p=pair_mps.solve(f.alpha,edges,chi)
        q=ex.decode(f.basis,r)
        ms=(time.perf_counter()-t)*1e3
        e=np.sum(np.sqrt(p/(1+np.sqrt(1-np.clip(p,0.,1.)))))
        return q,float(min(1.,e)),ms
    old,h0,t0=run(24);q,h,t=run(48);diff=H(q,old)
    assert diff<=h+h0+1.e-11
    r=dict(row['res']);r['mps48']=float(np.sqrt(max(0.,1.-np.sqrt(q)@W.mean(0))))
    return dict(case=row['case'],n=row['n'],seed=row['seed'],res=r,info=dict(bound=h,ms=t,diff=diff))
def report(w):
    print('73 sites, 2628 edges, 16 independent fits. Larger bond 48')
    for k in ('mps48','mps24','deph','prod','quad','dual'):print(k,average(w,k),comp(w,'mps48',k))
    for k in w[0]['info']:
        z=[r['info'][k] for r in w];print(k,np.mean(z),np.median(z),max(z))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('wide_check.json'));sys.exit()
    jobs=[r for r in study.read('multi_results.json') if r['info']['sites']==73]
    assert len(jobs)==16
    with ProcessPoolExecutor(4) as pool:w=list(pool.map(job,jobs))
    report(w)
    if '--save' in sys.argv:Path('wide_check.json').write_text(json.dumps(w))
    else:
        for r,s in zip(w,study.read('wide_check.json'),strict=True):
            assert r['seed']==s['seed'] and abs(r['res']['mps48']-s['res']['mps48'])<1.e-9
