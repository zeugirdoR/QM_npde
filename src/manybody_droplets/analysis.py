"""Paired summaries and rigorous bounds for the system-versus-environment cut."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.stats import t
from math import sqrt
from roots import Grid
import bath,truth
def read():
    r=json.loads(Path('trials.json').read_text())
    assert len(r)==len({x['seed'] for x in r})==320
    return r
def vec(r,k,key='H'):return np.array([x['scores'][k][key] for x in r])
def parts(rows):
    return [(law,n,[r for r in rows if r['law']==law and r['N']==n]) for law,d,b in truth.CASES
            for n in truth.SIZES if any(r['law']==law and r['N']==n for r in rows)]
def ci(rows,a,b):
    groups=[vec(z,a)-vec(z,b) for law,n,z in parts(rows)]
    v=np.array([x.var(ddof=1)/len(x) for x in groups])
    df=v.sum()**2/sum(a*a/(len(g)-1) for a,g in zip(v,groups))
    hw=t.ppf(.975,df)*sqrt(v.sum())/len(v)
    mu=np.mean([z.mean() for z in groups])
    return (mu,mu-hw,mu+hw)
def bounds(c,s,delta=.01):
    # For rho=|s*c><s*c|+diag(d), every rank-chi projector captures at most
    # ||s*c||^2 + sum of the largest chi entries of d.
    d=(1-s*s)*abs(c)**2
    j=0 if d.sum()<=delta else int(1+np.searchsorted(np.cumsum(np.sort(d)[::-1]),d.sum()-delta))
    return max(1,j),min(len(d),j+1)
def bond(row):
    g=Grid(row['d'],row['bits'])
    X=truth.data(row['law'],g,row['N'],row['seed'])
    b=bath.pilot(g.counts(X));basis,cut=row['info']['rule']
    if basis=='none':return dict(seed=row['seed'],lower=1,upper=1,purity=1.)
    c=bath.F(g,basis,b)
    s=bath.survival(abs(c)**2,bath.exposure(g,len(X),cut))
    a,bnd=bounds(c,s)
    assert abs(bath.purity(c,s)-row['info']['purity'])<1.e-10
    return dict(seed=row['seed'],lower=a,upper=bnd,purity=bath.purity(c,s))
def summary(rows,bonds):
    print('Number of cases and independent data sets',len(parts(rows)),len(rows))
    for k in ('tag','raw','blind','flag','same_flag','r1','prior','fast','direct','gaussian','walsh','sampled_ideal','readonly','sampled'):
        print('%16s mean H %.8f, mean H² %.8f, median ms %s'%(k,vec(rows,k).mean(),np.mean(vec(rows,k)**2),
            '%.5f'%np.median(vec(rows,k,'ms')) if 'ms' in rows[0]['scores'][k] else '-'))
    for k in ['tag','sampled']:
        for ref in ('raw','blind','flag','same_flag','r1','fast','direct','gaussian','walsh','prior'):
            gain=vec(rows,k)<vec(rows,ref)
            timing='n/a'
            if 'ms' in rows[0]['scores'][ref]:
                fast=vec(rows,k,'ms')<vec(rows,ref,'ms')
                timing='faster %d jointly %d'%(sum(fast),sum(fast&gain))
            print(k,'minus',ref,'%.8f [%.8f,%.8f]'%ci(rows,k,ref),'lower H',sum(gain),timing)
    print('Median expected copy count incl validation',np.median([r['expected_pilot_copies'] for r in rows]))
    print('Median expected copies per output shot of selected shot model',np.median([r['avg_bath_final'] for r in rows]))
    print('Number of chosen bases',Counter(r['info']['rule'][0] for r in rows))
    print('Median target-tag probability',np.median([r['info']['tagmass'] for r in rows]))
    print('Min, median, max purity',np.percentile([b['purity'] for b in bonds],[0,50,100]))
    print('99 percent Schmidt weight, median lower, upper, and max lower',np.median([b['lower'] for b in bonds]),np.median([b['upper'] for b in bonds]),max(b['lower'] for b in bonds))
    print('Max integrated SE',max(v['quad_se'] for r in rows for v in r['scores'].values()))
    for law,n,z in parts(rows):
        print(law,n,' '.join(k+' %.6f'%vec(z,k).mean() for k in ['tag','sampled','raw','flag','blind','prior','fast','direct']))
        ids={r['seed'] for r in z};labels=[b for b in bonds if b['seed'] in ids]
        print('Median purity, median chi lower bound, min and max lower bound',np.median([b['purity'] for b in labels]),np.median([b['lower'] for b in labels]),min(b['lower'] for b in labels),max(b['lower'] for b in labels))
def run():
    rows=read();b=[bond(z) for z in rows]
    Path('bonds.json').write_text(json.dumps(b,indent=1))
    for key in ('main','stress'):
        print(key)
        sub=[(r,j) for r,j in zip(rows,b) if r['cohort']==key]
        summary(*zip(*sub))
if __name__=='__main__':run()
