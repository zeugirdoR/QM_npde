"""Recalculate matched-run statistics, timing and selection summaries."""
from pathlib import Path
import json,truth
from collections import Counter
import numpy as np
from scipy.stats import t
from math import sqrt

def read():
    r=json.loads(Path('trials.json').read_text())
    assert len(r)==len({x['seed'] for x in r})==320
    for x in r:
        assert x['shots']==8*65536 and max(np.diff(x['loss']))<2.e-10
        assert len(x['loss'])==x['stop']+1
        assert x['gates']==2*x['d']*(x['bits']*x['d']-1)+1
        assert all(len(t)==3 and abs(np.median(t)-x['scores'][k]['ms'])<1.e-8 for k,t in x['clocks'].items())
    return r

def vec(z,k,metric='H'):return np.array([r['scores'][k][metric] for r in z])
def parts(z):
    for name,_,_ in truth.CASES:
        for n in truth.SIZES:
            s=[x for x in z if x['law']==name and x['N']==n]
            if s:yield name,n,s
def interval(z,k,ref):
    groups=[vec(x,k)-vec(x,ref) for name,n,x in parts(z)]
    v=np.array([x.var(ddof=1)/len(x) for x in groups])
    if sum(v)==0:
        mu=np.mean([x.mean() for x in groups]);return mu,mu,mu
    df=v.sum()**2/sum(a*a/(len(x)-1) for a,x in zip(v,groups))
    hw=t.ppf(.975,df)*sqrt(v.sum())/len(v)
    val=np.mean([x.mean() for x in groups])
    return val,val-hw,val+hw

def report(z):
    print('Cases',len(z),'max integration SE',max(q['quad_se'] for x in z for q in x['scores'].values()))
    for k in sorted(z[0]['scores']):
        ms='%.6f'%np.median(vec(z,k,'ms')) if 'ms' in z[0]['scores'][k] else '-'
        print('%17s mean H %.8f mean H2 %.8f median ms %s'%(k,vec(z,k).mean(),(vec(z,k)**2).mean(),ms))
    for k in ('deep','shots'):
        for ref in ('shallow','compact','tensor','spectral','transient','empirical','unrestricted'):
            count=vec(z,k)<vec(z,ref);msg=''
            if ref in z[0]['clocks']:
                speed=vec(z,k,'ms')<vec(z,ref,'ms')
                msg='faster %d both %d'%(speed.sum(),sum(count&speed))
            print(k,'minus',ref,'%.8f [%.8f, %.8f]'%interval(z,k,ref),'better',count.sum(),msg)
    print('Selected sweeps',Counter(x['stop'] for x in z))
    print('Total sweeps (refits)',sum(x['stop'] for x in z),'mean action before and after',*[np.mean([x['loss'][j] for x in z]) for j in (0,-1)])
    print('law n deep shallow compact tensor spectral transient shots  H wins over compact, median ms deep shallow compact, medians of midcut numerical and 99% ranks (state, positive root)')
    for name,n,r in parts(z):
        print(name,n,*['%.6f'%vec(r,k).mean() for k in ('deep','shallow','compact','tensor','spectral','transient','shots')],
              sum(vec(r,'deep')<vec(r,'compact')), *['%.3f'%np.median(vec(r,k,'ms')) for k in ('deep','shallow','compact')],
              *[np.median([x[key][k] for x in r]) for key in ('state_cut','root_cut') for k in ['numerical','r99']])
if __name__=='__main__':
    rows=read()
    for c in ['main','stress']:
        print(c);report([r for r in rows if r['cohort']==c])
