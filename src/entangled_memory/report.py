from pathlib import Path
import numpy as np,json
from scipy.stats import t
from collections import Counter
from bench import KEYS, SHOTS

def val(r,k,met='H'):return np.array([x['stats'][k][met] for x in r])
def read():
    cases=json.loads(Path('results.json').read_text())
    assert len(cases)==len({r['seed'] for r in cases})==256
    assert max(x['stats'][k]['resources']['drift'] for x in cases for k in ('ideal','shots'))<1e-7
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
    print('Rows',len(z),'max continuous integration SE',max(s['quad_se'] for r in z for s in r['stats'].values()))
    print('Max normalization drift',max(r['stats'][k]['resources']['drift'] for r in z for k in ('ideal','shots')))
    print('method, mean H, mean H², median fit time, median 1024-query time, median total, median stored entries')
    for k in KEYS:
        print(k,*['%.8f'%x for x in [val(z,k).mean(),(val(z,k)**2).mean()]+[np.median(val(z,k,met)) for met in ('fit_ms','batch_ms','ms','size')]])
    print('method vs comparator, paired mean H difference, lower, upper, H wins, faster, both')
    for k in ['ideal','shots']:
        for ref in ['hist','forest','grid','ideal','sine']:
            if ref==k:continue
            b=val(z,k)<val(z,ref)-1e-10;f=val(z,k,'ms')<val(z,ref,'ms')
            print(k,ref,*['%.8f'%x for x in interval(z,k,ref)],sum(b),sum(f),sum(b&f))
    print('H order',KEYS,'then median total CPU ms, then shot and exact modes')
    for key,r in groups(z):
        print(*key,*['%.6f'%val(r,k).mean() for k in KEYS],*['%.4f'%np.median(val(r,k,'ms')) for k in KEYS])
        for k in ('shots','ideal'):
            print(k,Counter(tuple(x['stats'][k]['rules']) for x in r).most_common(2))
    q=[r['stats']['shots']['resources'] for r in z]
    for key in ['splits','updates','max_stream']:
        v=np.array([r[key] for r in q]);print(key,'min median max',v.min(),np.median(v),v.max(),'median x shots',np.median(v)*SHOTS)
    print('Median CNOTs',np.median([r['updates']*r['K']*(r['K']-1) for r in q])*SHOTS)
    print('Median H between ideal and twist-free full laws',np.median([r['twist_distance'] for r in z]))
    print('Fitted rules differing from ideal',sum(r['stats']['shots']['rules']!=r['stats']['ideal']['rules'] for r in z))
if __name__=='__main__':report(read())
