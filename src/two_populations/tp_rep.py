"""A second independent test with frozen parameters. Larger pilot fraction as a sensitivity check."""
import sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import twopop as tp,tp_test as ev, signed as s,s_test,study,trials,truth
from experiment import comp,average
BASE=6143888512
def preds(v):
    p=ev.policy();x,k,ridge,t,gamma,L=p['net']
    a=tp.axis(v,x);b=tp.target(v,k)
    net,m=tp.run(a,b,p['net'][2:])
    return dict(net=net[0],matched=m[0],deph=tp.predict(v,p['deph'],'deph'),
        zero=a.r**2,root=tp.classical(a,b,*p['root'][2:4]))
def job(row):
    g,X,W,folds=s.data(row);w=W.mean(0)
    parts={}
    for k,F in [(2,folds),(8,s.split(g,X,folds=8))]:
        qs=[preds(v) for v in F]
        for name in qs[0]:parts[name+str(k)]=np.mean([z[name] for z in qs],0)
    parts.update(s_test.controls(g,X))
    res={k:float(np.sqrt(max(0.,1.-np.sqrt(tp.normalize(q))@w))) for k,q in parts.items()}
    return dict(row,res=res)
def report(rows):
    seeds={r['seed'] for r in rows}
    assert len(seeds)==len(rows)==384 and not seeds&set(study.read('tp_excluded.json')) and not seeds&{r['seed'] for r in study.read('tp_results.json')}
    for stress in [False,True]:
        w=[r for r in rows if r['case'].startswith('sign')==stress]
        print('STRESS' if stress else 'ORDINARY',len(w),'mean H, 8-fold minus row, 95% CI, W/T/L')
        for key in w[0]['res']:print(key,average(w,key),*comp(w,'net8',key))
        for key in ('matched2','deph2','zero2','root2','dual','quad'):
            print('2-fold minus',key,*comp(w,'net2',key))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('tp_rep.json'));sys.exit()
    jobs=[dict(case=trials.CASES[i][0],seed=BASE+i*1000000+n+349*j,n=n) for i in range(9) for n in truth.SIZES for j in range(24 if i<6 else 16)]
    with ProcessPoolExecutor(6) as pool:rows=list(pool.map(job,jobs,chunksize=2))
    report(rows)
    if '--save' in sys.argv:Path('tp_rep.json').write_text(json.dumps(rows,separators=(',',':')))
    else:
        for r,v in zip(rows,study.read('tp_rep.json'),strict=True):
            assert r['seed']==v['seed'] and max(abs(a-v['res'][k]) for k,a in r['res'].items())<2.e-9
