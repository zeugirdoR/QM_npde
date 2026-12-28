"""Exact finite-difference decomposition of H into linear and quadratic components."""
import json,sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pairamp as pa,amp_tune as tune,amp_test as ev,study
def effect(row):
    g,src,f,W=tune.data(row);w=W.mean(0);c=ev.policy()['net']
    p=pa.full(*f.setting(c[0],c[1:]))[0]
    m=pa.moments(p)[pa.xor(f.n)[0,1:]];x=m[:f.n]
    q=f.from_prob(p);v=f.independent(x)
    L=2*f.R[0]*((m-pa.rd.join(x))@f.R[1:])
    a,b=row['res']['net'],row['res']['ind']
    den=(np.sqrt(q)+np.sqrt(v))*(a+b)
    coeff=np.divide(-w,den,out=np.zeros_like(den),where=den>0)
    first=float(coeff@L);second=float(coeff@(q-v-L))
    assert abs(a-b-first-second)<1.e-10
    return dict(case=row['case'],n=row['n'],seed=row['seed'],res=dict(linear=first,quadratic=second,total=a-b,zero=0.),
                zero_den=int((den==0).sum()),exceeds=int(row['info']['netTV']>row['info']['B']+1.e-12))
def report(rows):
    for stress in [False,True]:
        w=[r for r in rows if r['case'].startswith('sign')==stress]
        print('STRESS' if stress else 'ORDINARY',len(w),'exceed old B',sum(r['exceeds'] for r in w),'zero denominator cells',sum(r['zero_den'] for r in w))
        for key in ['linear','quadratic','total']:print(key,study.interval(w,key,'zero'))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('amp_effect.json'));sys.exit()
    with ProcessPoolExecutor(6) as pool:rows=list(pool.map(effect,study.read('amp_results.json'),chunksize=3))
    report(rows)
    if '--save' in sys.argv:Path('amp_effect.json').write_text(json.dumps(rows))
    else:
        for r,v in zip(rows,study.read('amp_effect.json'),strict=True):assert r['seed']==v['seed'] and abs(r['res']['linear']-v['res']['linear'])<1.e-9
