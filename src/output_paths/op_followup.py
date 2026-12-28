"""Exploratory check of the two-fold sign effect on the independent cohort."""
import sys,json,time
from pathlib import Path
import numpy as np
import op_test as test,op_tune as dev,study,twopop as tp
from experiment import comp,average
def job(row):
    g,X,W,folds=dev.folds_for(row,2);w=W.mean(0)
    units=[test.unit(v,2,False) for v in folds]
    q,info=test.evaluate(units,2,False,None)
    return dict(seed=row['seed'],case=row['case'],n=row['n'],res={k:float(np.sqrt(max(0.,1.-np.sqrt(tp.normalize(z))@w))) for k,z in q.items()})
def report(rows):
    assert [r['seed'] for r in rows]==[r['seed'] for r in study.read('op_rep.json') if r['case'].startswith('sign')]
    for k in ('net','off','twirl','twirl_opt','history','damp','strong','strong_twirl'):
        print(k,average(rows,k),*comp(rows,'net',k))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('op_followup.json'));sys.exit()
    rows=[job(r) for r in test.jobs('rep') if r['case'].startswith('sign')]
    report(rows)
    if '--save' in sys.argv:Path('op_followup.json').write_text(json.dumps(rows))
    else:
        for x,v in zip(rows,study.read('op_followup.json'),strict=True):
            assert max(abs(x['res'][k]-y) for k,y in v['res'].items())<2.e-9
