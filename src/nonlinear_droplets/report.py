from pathlib import Path
import numpy as np,json
from scipy.stats import t
from collections import Counter
from bench import KEYS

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
    print('method, mean H, mean H², median fit, batch, total CPU ms')
    for k in KEYS:
        print(k,*['%.9f'%v for v in [val(z,k).mean(),(val(z,k)**2).mean()]+[np.median(val(z,k,j)) for j in ['fit_ms','batch_ms','ms']]])
    print('paired H mean delta, lower, upper, H wins, faster, both')
    for k in ('ideal','fixed','shots','tuned'):
        for ref in ('grid','heat','forest','wiener','hard','fixed'):
            if k==ref:continue
            fast=val(z,k,'ms')<val(z,ref,'ms'); better=val(z,k)<val(z,ref)-1.e-12
            print(k,ref,*['%.8f'%v for v in interval(z,k,ref)],sum(better),sum(fast),sum(better&fast))
    print('groups, mean H',*KEYS)
    for (law,n),sub in groups(z):
        print(law,n,*['%.6f'%val(sub,k).mean() for k in KEYS])
    print('min, median, max')
    for a in ('leak','gap','j'):
        v=[r[a] for r in z];print(a,min(v),np.median(v),max(v))
    x=val(z,'fixed','s');print('s',min(x),np.median(x),max(x))
    print('max population integration SE',max(row['quad_se'] for r in z for row in r['stats'].values()))
    print('Trials with negative amplitudes',sum(val(z,'ideal','neg_mass')>1.e-17),'max negative squared mass',max(val(z,'ideal','neg_mass')))
    print('R',Counter(val(z,'ideal','R')),'tuned',Counter(val(z,'tuned','R')))
if __name__=='__main__':report(read())
