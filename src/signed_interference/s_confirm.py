"""Fresh, frozen half-pulse replication and eight-fold comparison after the development sweep."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json,sys
import numpy as np
import signed as s,s_test as ev,study,trials,truth
from experiment import average,comp
BASE=4813926134
def job(r):
    cfg=ev.policy();x=cfg['net'][0]
    g,X,W,pairs=s.data(r);w=W.mean(0)
    law=ev.controls(g,X);res={k:float(np.sqrt(max(0,1.-np.sqrt(q)@w))) for k,q in law.items()}
    for folds in (2,8):
        if folds==8:pairs=s.split(g,X,folds=8)
        rows=[]
        for v in pairs:
            f=v.f;n=f.n;q0,D,a=v.params(cfg['net']);a=a*.5
            p=f.from_prob(s.dense(n,a,x)[0])
            q=dict(net=p,null=q0,matched=f.from_prob(s.dense(n,a,x,True)[0]),
                deph=v.law(cfg['deph'],'deph'),root=v.law(cfg['root'],'class'),
                reverse=f.from_prob(s.dense(n,-a,x)[0]),projected=s.classical(q0,D,a))
            rows.append(q)
        for k in rows[0]:
            z=np.mean([q[k] for q in rows],axis=0);res[k+str(folds)]=float(np.sqrt(max(0,1.-np.sqrt(z)@w)))
    return dict(r,res=res)
def report(rows):
    excluded=set(study.read('s_excluded.json'))
    for name in ('s_results.json','s_wide.json'):excluded|={r['seed'] for r in study.read(name)}
    assert len(rows)==len({r['seed'] for r in rows})==360 and not excluded&{r['seed'] for r in rows}
    for stress in (False,True):
        w=[r for r in rows if r['case'].startswith('sign')==stress]
        print('STRESS' if stress else 'ORDINARY',len(w))
        for folds in ('2','8'):
            print('folds',folds)
            for k in ('net','null','matched','deph','reverse','projected','root','quad','dual'):
                target=k if k in ('quad','dual') else k+folds
                print(k,average(w,target),comp(w,'net'+folds,target))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('s_confirm.json'));sys.exit()
    jobs=[dict(case=trials.CASES[i][0],n=n,seed=BASE+i*1000000+n+277*j) for i in range(9) for n in truth.SIZES for j in range(20)]
    with ProcessPoolExecutor(7) as pool:rows=list(pool.map(job,jobs,chunksize=2))
    report(rows)
    if '--save' in sys.argv:Path('s_confirm.json').write_text(json.dumps(rows))
    else:
        for r,t in zip(rows,study.read('s_confirm.json'),strict=True):assert r['seed']==t['seed'] and max(abs(a-t['res'][k]) for k,a in r['res'].items())<1.e-9
