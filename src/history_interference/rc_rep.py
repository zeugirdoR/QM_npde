"""Independent replication under two pilot fractions. No retuning."""
import sys,json,study,signed as sg,twopop as tp,rc_test as ev,trials,s_test,truth
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from experiment import average,comp
BASE=10185177612
def job(row):
    g,X,W,folds=sg.data(row);w=W.mean(0);parts={}
    for split,units in [(2,folds),(8,sg.split(g,X,folds=8))]:
        q=[ev.unit(v,w,None,shots=False)[0] for v in units]
        for k in ('net','matched_deph','deph','matched_return_only','previous_dynamic','old_damp','scalar','surrogate','root','zero'):
            parts[k+str(split)]=np.mean([z[k] for z in q],0)
    parts.update(s_test.controls(g,X))
    res={k:float(np.sqrt(max(0.,1.-np.sqrt(tp.normalize(q))@w))) for k,q in parts.items()}
    return dict(row,res=res)
def report(rows):
    seeds={r['seed'] for r in rows}
    assert len(seeds)==len(rows)==384 and not seeds&set(study.read('rc_excluded.json')) and not seeds&{r['seed'] for r in study.read('rc_results.json')}
    for stress in [False,True]:
        w=[r for r in rows if r['case'].startswith('sign')==stress]
        for split in ['2','8']:
            print('STRESS' if stress else 'ORDINARY',len(w),split,'fold mean H, coherent minus comparator, 95% CI, W/T/L')
            for key in w[0]['res']:
                if key[-1].isdigit() and not key.endswith(split):continue
                print(key,'%.11f'%average(w,key),*comp(w,'net'+split,key))
        print('eight minus two:',*comp(w,'net8','net2'))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('rc_rep.json'));sys.exit()
    jobs=[dict(case=trials.CASES[i][0],seed=BASE+i*1000000+n+479*j,n=n) for i in range(9) for n in truth.SIZES for j in range(24 if i<6 else 16)]
    with ProcessPoolExecutor(6) as pool:rows=list(pool.map(job,jobs,chunksize=1))
    report(rows)
    if '--save' in sys.argv:Path('rc_rep.json').write_text(json.dumps(rows,separators=(',',':')))
    else:
        for r,v in zip(rows,study.read('rc_rep.json'),strict=True):
            assert r['seed']==v['seed'] and max(abs(a-v['res'][k]) for k,a in r['res'].items())<2.e-9
