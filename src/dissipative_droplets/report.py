from pathlib import Path
import numpy as np,json
from scipy.stats import t
from collections import Counter
from bench import KEYS, SHOTS

def val(r,k,met='H'):return np.array([x['stats'][k][met] for x in r])
def read():
    cases=json.loads(Path('results.json').read_text())
    assert len(cases)==len({r['seed'] for r in cases})==256
    for r in cases:
        for k in KEYS:
            assert len(r['clocks'][k])==3
            assert np.allclose(np.median(r['clocks'][k],axis=0),[r['stats'][k][j] for j in ['fit_ms','batch_ms','ms']])
    return cases
def groups(z):
    for k in dict.fromkeys((r['law'],r['N']) for r in z):
        sub=[r for r in z if (r['law'],r['N'])==k]
        yield k,sub
def interval(z,k,ref):
    chunks=[val(r,k)-val(r,ref) for _,r in groups(z)]
    v=np.array([x.var(ddof=1)/len(x) for x in chunks]);m=np.mean([x.mean() for x in chunks])
    if v.sum()==0:return (m,m,m)
    df=v.sum()**2/sum(y*y/(len(x)-1) for x,y in zip(chunks,v))
    h=t.ppf(.975,df)*np.sqrt(v.sum())/len(v)
    return (m,m-h,m+h)
def report(z):
    resource=[r['stats']['shots']['resources'] for r in z]
    assert all(r['shots']==SHOTS*r['splits'] and r['draws']==128*r['shots'] and r['cycles']==4*r['shots'] and 0<=r['ones']<=r['shots'] for r in resource)
    print('rows',len(z),'max integration SE',max(s['quad_se'] for r in z for s in r['stats'].values()))
    print('method, mean H, mean H², median fit ms, median 1024-query ms, median total ms, median stored entries')
    for k in KEYS:
        print(k,*['%.8f'%x for x in [val(z,k).mean(),(val(z,k)**2).mean()]+[np.median(val(z,k,met)) for met in ('fit_ms','batch_ms','ms','size')]])
    print('method vs comparator, paired mean H difference, 95% lower, upper, H wins, faster, both')
    for k in ('steady','finite','shots'):
        for ref in ('hist','forest','grid','steady'):
            if ref==k:continue
            better=val(z,k)<val(z,ref);fast=val(z,k,'ms')<val(z,ref,'ms')
            print(k,ref,*['%.10f'%x for x in interval(z,k,ref)],better.sum(),fast.sum(),(fast&better).sum())
    print('group mean H',*KEYS)
    for (law,n),r in groups(z):
        print(law,n,*['%.6f'%val(r,k).mean() for k in KEYS])
    print('resource min median max')
    for key in ('splits','shots','cycles','draws'):
        s=[r[key] for r in resource];print(key,min(s),np.median(s),max(s))
    print('max and median H between stationary and four cycles',max(r['mixing_distance'] for r in z),np.median([r['mixing_distance'] for r in z]))
    for k in ('finite','hist','shots'):
        print('selected rules differ from steady,',k,sum(r['stats'][k]['rules']!=r['stats']['steady']['rules'] for r in z))
if __name__=='__main__':report(read())
