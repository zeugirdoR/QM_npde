import xc_data as ds,model,droplet
from ip import *
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import t
def records(dev,fine):
    base=ds.jobs('dev' if dev else 'main',fine)
    shift=214076390700 if dev else 341195503515
    return [dict(r,seed=r['seed']+shift,part='calibration' if dev else 'test') for r in base if not fine or r['d']*r['b']==12]
def check_seeds():
    old={j['seed'] for p in ['main','repeat','dev'] for j in ds.jobs(p,True)}
    old|=set(json.loads(Path('xc_excluded.json').read_text()))
    old|={r['seed']+8636441032 for r in ds.jobs('repeat',True)}
    used={}
    for dev in [True,False]:
        for fine in [True,False]:
            for r in records(dev,fine):
                k=(r['case'],r['n'],r['part'])
                assert r['seed'] not in old and used.get(r['seed'],k)==k
                used[r['seed']]=k
    assert len(used)==576
    print('144 development and 432 distinct test datasets, including 48 sign12')
def opt(P,Q,W,nd):
    delta=Q-P
    def deriv(l):return np.sum(W*delta/np.sqrt(np.maximum(1e-35,P+l*delta)))
    def loss(l):return 4*(1-np.sum(W*np.sqrt(np.maximum(0.,blend(P,Q,l))))/nd)
    if deriv(0)<=0:l=0.
    elif deriv(1)>=0:l=1.
    else:
        a,b=0.,1.
        for _ in range(29):
            m=(a+b)/2
            if deriv(m)>0:a=m
            else:b=m
        l=(a+b)/2
    return [float(loss(l)),float(l),float(loss(1.))]
def interval(rows,k,b,I=False):
    vals=defaultdict(list)
    for r in rows:
        a,c=r['res'][k],r['res'][b];vals[r['case'],r['n']].append(4*(a*a-c*c) if I else a-c)
    x=np.array(list(vals.values()));v=x.var(axis=1,ddof=1)/x.shape[1];mu=x.mean()
    if v.sum()<1.e-34:return np.full(3,mu)
    e=t.ppf(.975,v.sum()**2/(np.sum(v*v)/ (x.shape[1]-1)))*np.sqrt(v.sum())/len(x)
    return np.array([mu,mu-e,mu+e])
def avg(rows,key):return float(np.mean([r['res'][key] for r in rows]))
