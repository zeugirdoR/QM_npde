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
    for k in ('full','tuned','shots'):
        for ref in ('base','grid','wiener','amplified','prior','forest','reverse','dephased','full'):
            if ref==k:continue
            fast=val(z,k,'ms')<val(z,ref,'ms');better=val(z,k)<val(z,ref)-1.e-12
            print(k,ref,*['%.9f'%v for v in interval(z,k,ref)],sum(better),sum(fast),sum(better&fast))
    print('groups, mean H',*KEYS)
    for (law,n),sub in groups(z):
        print(law,n,*['%.7f'%val(sub,k).mean() for k in KEYS])
    print('min, median, max')
    for a in ('channels','Z','action'):
        v=val(z,'full',a);print(a,min(v),np.median(v),max(v))
    for a in ('order_gap','dephase_gap','heat_gap'):
        v=[r[a] for r in z];print(a,min(v),np.median(v),max(v))
    print('max population integration SE',max(row['quad_se'] for r in z for row in r['stats'].values()))
    print('tuning',Counter(val(z,'tuned','gamma')),Counter(val(z,'full','t')))
if __name__=='__main__':report(read())
