"""Audit the unrounded paired outcomes of the saved trial suite."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.stats import t
from math import sqrt
import truth

def read():
    rows=json.loads(Path('trials.json').read_text())
    assert len(rows)==len({r['seed'] for r in rows})==320
    assert all(r['shots']==18*65536 and r['jobs']==18 for r in rows)
    return rows

def vec(rows,k,v='H'):
    return np.array([r['scores'][k][v] for r in rows])

def strata(rows):
    for law,d,b in truth.CASES:
        for n in truth.SIZES:
            z=[r for r in rows if r['law']==law and r['N']==n]
            if z:yield law,n,z

def stat(rows,k,ref):
    groups=[vec(z,k)-vec(z,ref) for _,_,z in strata(rows)]
    var=np.array([x.var(ddof=1)/len(x) for x in groups])
    df=var.sum()**2/sum(v*v/(len(x)-1) for x,v in zip(groups,var))
    hw=t.ppf(.975,df)*sqrt(var.sum())/len(var)
    mu=np.mean([z.mean() for z in groups])
    return mu,mu-hw,mu+hw

def table(rows):
    keys=list(rows[0]['scores'])
    print('Samples',len(rows),'max quadrature SE',max(x['quad_se'] for r in rows for x in r['scores'].values()))
    for k in keys:
        v=vec(rows,k)
        assert (v>=0).all() and (v<=1).all()
        print('%20s mean H %.8f mean H2 %.8f median ms %s'%(k,v.mean(),np.mean(v**2),
              '%.6f'%np.median(vec(rows,k,'ms')) if 'ms' in rows[0]['scores'][k] else '-'))
    for k in ('memory','sampled','quiet'):
        for ref in keys:
            if k==ref:continue
            if k!='memory' and ref not in ('memory','fast','prior','direct','fresh','classical'):continue
            err=vec(rows,k)<vec(rows,ref)
            timing=''
            if 'ms' in rows[0]['scores'][ref]:
                faster=vec(rows,k,'ms')<vec(rows,ref,'ms')
                timing=' faster %d joint %d'%(sum(faster),sum(err&faster))
            print(k,'minus',ref,'%.8f [%.8f, %.8f]'%stat(rows,k,ref),'wins %d'%sum(err)+timing)
    for k in rows[0]['matched_tv']:
        print('TV',k,np.percentile([r['matched_tv'][k] for r in rows],[0,50,100]))
    print('Ideal basis choices',Counter(r['rule'][0] for r in rows))
    print('Finite-shot choices',Counter(r['shot_rule'][0] for r in rows))
    print('law n memory quiet fresh reset dephase classical fast prior sampled')
    for law,n,z in strata(rows):
        print(law,n,*['%.6f'%vec(z,k).mean() for k in 'memory quiet fresh reset dephase classical fast prior sampled'.split()])
if __name__=='__main__':
    rows=read()
    for key in ['main','stress']:
        print(key);table([x for x in rows if x['cohort']==key])
