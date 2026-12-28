"""Describe paired differences by test condition. Never use the truth in fitting."""
import numpy as np
from math import sqrt
from collections import Counter
from scipy.stats import t
from pathlib import Path
import json
from truth import CASES,SIZES
def vec(rows,k,v='H'):
    return np.array([r['scores'][k][v] for r in rows])
def parts(rows):
    return [(law,n,[x for x in rows if x['law']==law and x['N']==n])
        for law,d,b in CASES for n in SIZES if any(x['law']==law and x['N']==n for x in rows)]
def interval(rows,key,ref):
    z=[vec(x,key)-vec(x,ref) for law,n,x in parts(rows)]
    var=np.array([a.var(ddof=1)/len(a) for a in z]);df=var.sum()**2/sum(x**2/(len(y)-1) for x,y in zip(var,z))
    hw=t.ppf(.975,df)*sqrt(var.sum())/len(z)
    mean=np.mean([a.mean() for a in z])
    return mean,mean-hw,mean+hw
def read():
    r=json.loads(Path('trials.json').read_text())
    assert len(r)==len(set(a['seed'] for a in r))==320
    return r
def summary(rows):
    print('Cases, number of datasets',len(parts(rows)),len(rows))
    for k in rows[0]['scores']:
        h=vec(rows,k)
        print('%20s H %.7f  mean H2 %.8f  median CPU ms %s'%(k,h.mean(),(h*h).mean(),
            '%.5f'%np.median(vec(rows,k,'ms')) if 'ms' in rows[0]['scores'][k] else '-'))
    print('Paired mean H differences and nominal 95% intervals, negative favors first. Strict wins = lower H or faster.')
    for k in ['ordered','shortcut','sampled','host']:
        for ref in ['gaussian','walsh','direct','fast','hist','shortcut']:
            if k==ref:continue
            diff=vec(rows,k)-vec(rows,ref)
            fast=vec(rows,k,'ms')<vec(rows,ref,'ms')
            print(k,ref,('same law' if ref=='shortcut' and k=='ordered' else '%.8f [%.8f,%.8f]'%interval(rows,k,ref)),
                'wins H, CPU, both',('identical' if ref=='shortcut' and k=='ordered' else int(sum(diff<0))),int(sum(fast)),('-' if ref=='shortcut' and k=='ordered' else int(sum((diff<0)&fast))))
    for ref in ['terminal','fixed','reversed','simultaneous','reverse_tuned','simultaneous_tuned','sampled_ideal','read_only','sampled']:
        print('ordered vs',ref,'%.8f [%.8f,%.8f]'%interval(rows,'ordered',ref))
    print('Time-stop choices',Counter(r['rule'][1] for r in rows),'bases',Counter(r['rule'][0] for r in rows))
    print('Pulse counts',Counter(r['pulses'] for r in rows))
    print('Multi-pulse fits',sum(r['pulses']>=2 for r in rows))
    print('Exact versus sampled selection agreement',sum(r['rule']==r['sampled_info']['rule'] for r in rows))
    print('Max shortcut error',max(r['max_diff'] for r in rows))
    print('Mean, max negative probability mass',np.mean([r['negative_mass'] for r in rows]),max(r['negative_mass'] for r in rows))
    print('Reverse TV median and max',np.median([r['reverse_tv'] for r in rows]),max(r['reverse_tv'] for r in rows))
    print('Median jobs',np.median([len(r['sampled_info']['jobs']) for r in rows]))
    for name in ('shots','pulse_executions','compiled_ry'):
        print('Median',name,np.median([r['sampled_info'][name] for r in rows]))
    for name in ('width','cx','ccx','ry'):
        print('Median',name,np.median([r['resource'][name] for r in rows]))
    print('Maximum estimated integration SE',max(y['quad_se'] for r in rows for y in r['scores'].values()))
    for law,n,z in parts(rows):
        print(law,n,'group mean H and median ms')
        for k in ('ordered','shortcut','direct','fast','gaussian','walsh','sampled','host'):
            print(k,'%.7f %.4f'%(vec(z,k).mean(),np.median(vec(z,k,'ms'))))
        for ref in ('direct','fast','gaussian','walsh'):
            diff=vec(z,'ordered')-vec(z,ref)
            fast=vec(z,'ordered','ms')<vec(z,ref,'ms')
            print('ordered minus',ref,'%.7f [%.7f,%.7f]'%interval(z,'ordered',ref),
                  'H, time, both wins',sum(diff<0),sum(fast),sum((diff<0)&fast))
if __name__=='__main__':
    trials=read()
    for c in ('main','extra'):
        print(c);summary([r for r in trials if r['cohort']==c])
