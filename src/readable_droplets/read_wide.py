"""Larger banks at 12 grid bits. Reuse the main settings without refitting."""
import numpy as np,sys,json,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import read_test as ev,readable as rd,study,trials,truth,turns,all_mps
from experiment import H,average,comp
BASE=3724165027
def fit_row(r):
    name=r['case'];_,d,b=next(z for z in trials.CASES if z[0]==name)
    g=rd.Grid(d,b);X,W=trials.sample(name,g,r['n'],r['seed'])
    src=turns.source(g,X)
    return g,src,rd.encode(g,src,True),W.mean(0)
def job(job):
    i,n,j=job;name,d,b=trials.CASES[i]
    r=dict(case=name,n=n,seed=BASE+1000000*i+n+223*j)
    cfg=ev.policy()
    g,src,f,w=fit_row(r);assert f.n==78
    q=ev.controls(g,src,f,cfg);q['matched']=f.law(cfg['net'],'deph')
    info=dict(active=int(sum(f.energy>1e-18)),mass=float(f.energy.sum()))
    alpha,edges=f.circuit(cfg['net'])
    for chi in (24,48):
        start=time.perf_counter();x,C,p=all_mps.solve(alpha,edges,chi)
        q['mps'+str(chi)]=f.decode(rd.join(x,C))
        info['ms'+str(chi)]=float(1000*(time.perf_counter()-start))
        info['bound'+str(chi)]=all_mps.hellinger_bound(p)
    q['single']=f.independent(x)
    info['diff']=H(q['mps24'],q['mps48']);info['pair']=H(q['single'],q['mps48'])
    assert info['diff']<=info['bound24']+info['bound48']+1e-10
    r.update(res={k:float(np.sqrt(max(0.,1.-np.sqrt(v)@w))) for k,v in q.items()},info=info)
    return r
def report(rows):
    seeds={r['seed'] for r in rows};assert len(seeds)==len(rows)==24
    assert not seeds&(set(study.read('read_excluded.json'))|{r['seed'] for r in study.read('read_results.json')})
    for name in ['joint','bend','sign12']:
        w=[r for r in rows if r['case']==name]
        print(name,len(w))
        for k in w[0]['res']:print(k,average(w,k),study.interval(w,'mps48',k))
        for k in w[0]['info']:
            a=[r['info'][k] for r in w];print(k,np.mean(a),np.median(a),max(a))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('wide_read.json'));sys.exit()
    jobs=[(i,n,j) for i in (3,5,8) for n in truth.SIZES for j in range(4)]
    with ProcessPoolExecutor(5) as pool:rows=list(pool.map(job,jobs))
    report(rows)
    if '--save' in sys.argv:Path('wide_read.json').write_text(json.dumps(rows))
    else:
        for r,v in zip(rows,study.read('wide_read.json'),strict=True):
            assert r['seed']==v['seed'] and max(abs(a-v['res'][k]) for k,a in r['res'].items())<1e-8
