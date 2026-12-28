"""Fourth-degree readout at 78 sites. Independent held-out observations."""
import sys,time,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pairamp as pa,amp_tune as tune, study, trials, truth, overlap,turns, all_mps,fourmps
from experiment import H,average,comp
BASE=4159113753
def job(r):
    g,src,f,W=tune.data(r,78);w=W.mean(0)
    cfg=study.read('amp_policy.json')['0'];alpha,edges=f.circuit(cfg['net'])
    info=dict(mass=float(f.E.sum()),pairs=float(f.E[78:].sum()),active=int(sum(f.E>0)))
    keep=np.r_[True,f.E>0];R=f.R[keep]
    q={};K=2*np.sqrt(info['mass'])
    for chi in [24,48]:
        t=time.perf_counter();G,d=fourmps.solve(alpha,edges,chi)
        s=str(chi);info['ms'+s]=1.e3*(time.perf_counter()-t)
        info['bound'+s]=min(1.,K)*all_mps.hellinger_bound(d)
        t=time.perf_counter()
        q['mps'+s]=pa.law(np.einsum('ij,ij->j',R,G[np.ix_(keep,keep)]@R))
        info['readms'+s]=1.e3*(time.perf_counter()-t)
        m=G[0,1:].copy()
        del G
    info['diff']=H(q['mps48'],q['mps24'])
    assert info['diff']<=info['bound24']+info['bound48']+1.e-10
    q['diag']=f.diag(m);q['single']=f.independent(m[:f.n])
    info['pairTV']=float(abs(q['mps48']-q['single']).sum()/2)
    info['diagH']=H(q['mps48'],q['diag'])
    q['deph']=f.law(cfg['deph'],'deph');q['matched']=f.law(cfg['net'],'deph')
    q['class']=tune.classical(f,cfg['class']);q['prod']=f.law(cfg['prod'],'prod')
    C=overlap.Cuts(src[2],overlap.split(g.d,g.bits))
    q['quad']=overlap.positive(src[2]+.08**2*overlap.diag_phase2(C))
    q['dual']=turns.Features(g,src).build(1.).shrink(.35,.1)
    return dict(r,info=info,res={k:float(np.sqrt(max(0,1-np.sqrt(v)@w))) for k,v in q.items()})
def report(rows):
    seeds={r['seed'] for r in rows};assert len(seeds)==len(rows)==24 and not seeds&set(study.read('amp_excluded.json'))
    if Path('amp_results.json').exists():assert not seeds&{r['seed'] for r in study.read('amp_results.json')}
    for case in ['joint','bend','sign12']:
        w=[r for r in rows if r['case']==case]
        print(case,len(w))
        for k in w[0]['res']:print(k,average(w,k),comp(w,'mps48',k))
        for k in w[0]['info']:
            v=[r['info'][k] for r in w];print(k,'mean median max',np.mean(v),np.median(v),max(v))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('amp_wide.json'));sys.exit()
    jobs=[dict(case=trials.CASES[i][0],seed=BASE+i*1000000+n+271*j,n=n) for i in [3,5,8] for n in truth.SIZES for j in range(4)]
    if '--one' in sys.argv:print(job(jobs[-2]));sys.exit()
    with ProcessPoolExecutor(5) as pool:rows=list(pool.map(job,jobs))
    report(rows)
    if '--save' in sys.argv:Path('amp_wide.json').write_text(json.dumps(rows))
    else:
        for r,s in zip(rows,study.read('amp_wide.json'),strict=True):
            assert r['seed']==s['seed'] and max(abs(a-s['res'][k]) for k,a in r['res'].items())<1.e-8
