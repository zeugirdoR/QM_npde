"""Additional independent test of whether the eight-fold gain is coherence-specific."""
import sys,json,study,signed as sg,twopop as tp,hm_test as ev,trials,s_test,truth
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from experiment import average,comp
BASE=13154715928
def job(row):
    name=row['case'];_,d,b=next(y for y in trials.CASES if y[0]==name)
    g=sg.Grid(d,b);X,W=trials.sample(name,g,row['n'],row['seed']);w=W.mean(0)
    units=sg.split(g,X,folds=8);q=[ev.unit(v,w,None,shots=False)[0] for v in units]
    parts={k:np.mean([z[k] for z in q],0) for k in ('net','matched_deph','matched_off','deph','old_damp','scalar','zero')}
    parts.update(s_test.controls(g,X))
    res={k:float(np.sqrt(max(0.,1.-np.sqrt(tp.normalize(y))@w))) for k,y in parts.items()}
    return dict(row,res=res)
def report(rows):
    seeds={r['seed'] for r in rows}
    avoid=set(study.read('hm_excluded.json'))
    for path in ('hm_results.json','hm_rep.json'):avoid.update(r['seed'] for r in study.read(path))
    assert len(seeds)==len(rows)==384 and not seeds&avoid
    for stress in [False,True]:
        w=[r for r in rows if r['case'].startswith('sign')==stress]
        print('STRESS' if stress else 'ORDINARY',len(w),'eight folds, mean H, net minus alternative, CI, W/T/L')
        for key in w[0]['res']:print(key,'%.11f'%average(w,key),*comp(w,'net',key))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('hm_eight.json'));sys.exit()
    jobs=[dict(case=trials.CASES[i][0],seed=BASE+i*1000000+n+521*j,n=n) for i in range(9) for n in truth.SIZES for j in range(24 if i<6 else 16)]
    with ProcessPoolExecutor(8) as pool:rows=list(pool.map(job,jobs,chunksize=1))
    report(rows)
    if '--save' in sys.argv:Path('hm_eight.json').write_text(json.dumps(rows,separators=(',',':')))
    else:
        for r,v in zip(rows,study.read('hm_eight.json'),strict=True):
            assert r['seed']==v['seed'] and max(abs(a-v['res'][k]) for k,a in r['res'].items())<2.e-9
