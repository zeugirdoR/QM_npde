from math import sqrt
from collections import Counter
from pathlib import Path
import json,numpy as np
from scipy.stats import t
import truth

def read():
    r=json.loads(Path('trials.json').read_text())
    assert len(r)==len({x['seed'] for x in r})==320
    for x in r:
        assert x['shots']==8*65536 and max(np.diff(x['trace']))<2.e-10
        assert abs(x['trace'][-1]-x['actions']['joint'])<1.e-10
        assert x['actions']['free']<=min(x['actions'].values())+1.e-10
        assert all(abs(np.median(v)-x['scores'][k]['ms'])<1.e-9 for k,v in x['times'].items())
    return r

def vec(z,k,metric='H'):return np.array([r['scores'][k][metric] for r in z])
def parts(rows):
    for name,d,b in truth.CASES:
        for n in truth.SIZES:
            z=[r for r in rows if r['law']==name and r['N']==n]
            if z:yield name,n,z

def interval(rows,k,ref):
    groups=[vec(z,k)-vec(z,ref) for _,_,z in parts(rows)]
    v=np.array([x.var(ddof=1)/len(x) for x in groups])
    df=v.sum()**2/sum(a*a/(len(x)-1) for a,x in zip(v,groups))
    hw=t.ppf(.975,df)*sqrt(v.sum())/len(v)
    val=np.mean([x.mean() for x in groups])
    return val,val-hw,val+hw

def report(z):
    print('Cases',len(z),'Max numerical integration SE',max(p['quad_se'] for x in z for p in x['scores'].values()))
    for k in z[0]['scores']:
        ms='%.6f'%np.median(vec(z,k,'ms')) if k in z[0]['times'] else '-'
        print('%11s mean H %.8f mean H2 %.8f median ms %s'%(k,vec(z,k).mean(),(vec(z,k)**2).mean(),ms))
    for k in ('joint','shots'):
        for ref in (z[0]['scores'] if k=='joint' else ['free','fast','joint','spectral']):
            if k==ref:continue
            count=vec(z,k)<vec(z,ref);msg=''
            if ref in z[0]['times'] and k in z[0]['times']:
                speed=vec(z,k,'ms')<vec(z,ref,'ms')
                msg='faster %d both %d'%(speed.sum(),sum(count&speed))
            print(k,'minus',ref,'%.8f [%.8f, %.8f]'%interval(z,k,ref),'better',count.sum(),msg)
    print('Median memory entropy, median TV on dephasing in mid-circuit',*[np.median([x[k] for x in z]) for k in ['entropy','memory_TV']])
    print('Selected sweeps',Counter(r['stop'] for r in z))
    print('Sweep count',sum(len(r['trace'])-1 for r in z),'initial and final mean A',*[np.mean([r['trace'][j] for r in z]) for j in (0,-1)])
    print('Mean action',[(k,np.mean([r['actions'][k] for r in z])) for k in z[0]['actions']])
    print('law n joint fast free dephase product shots raw win vs fast')
    for name,n,rows in parts(z):
        print(name,n,*['%.6f'%vec(rows,k).mean() for k in ('joint','fast','free','dephase','product','shots','raw')],sum(vec(rows,'joint')<vec(rows,'fast')))
if __name__=='__main__':
    rows=read()
    for s in ('main','stress'):
        print(s);report([x for x in rows if x['cohort']==s])
