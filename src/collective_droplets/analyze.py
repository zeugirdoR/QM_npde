"""Audit pairing and calculate the secondary pooled head-to-head intervals."""
import json
import numpy as np
from math import sqrt
from scipy.stats import t
from pathlib import Path
from study import CASES,SIZES
def load():
    trial=json.loads(Path('trials.json').read_text())
    replica=json.loads(Path('replication.json').read_text())
    main=[[x['law'],x['N'],x['seed'],x['scores']['collective']['H'],x['scores']['direct']['H']] for x in trial if x['cohort']=='main']
    assert len(main)==256 and len(replica)==512 and len(trial)==512
    ids=[r['seed'] for r in trial]+[r[2] for r in replica]
    assert len(ids)==len(set(ids))
    return main,replica
def paired(rows):
    allsets=[]
    for law,_,_ in CASES[:4]:
        for n in SIZES:
            data=np.array([[r[3],r[4]] for r in rows if r[0]==law and r[1]==n])
            delta=data[:,0]-data[:,1]
            se=delta.std(ddof=1)/sqrt(len(delta))
            half=t.ppf(.975,len(data)-1)*se
            allsets.append(dict(law=law,N=n,n=len(data),H=float(data[:,0].mean()),direct=float(data[:,1].mean()),
               diff=float(delta.mean()),half=float(half),se=float(se),wins=int(sum(delta<0))))
    v=np.array([r['se']**2 for r in allsets])
    df=v.sum()**2/sum(x**2/(r['n']-1) for r,x in zip(allsets,v))
    e=t.ppf(.975,df)*sqrt(v.sum())/len(allsets)
    allsets.append(dict(law='pooled',N=0,n=len(rows),H=float(np.mean([r[3] for r in rows])),
        direct=float(np.mean([r[4] for r in rows])),diff=float(np.mean([r[3]-r[4] for r in rows])),
        half=float(e),wins=sum(r[3]<r[4] for r in rows)))
    return allsets
if __name__=='__main__':
    a,b=load()
    for label,rows in [('Main',a),('Replication',b),('Combined descriptive',a+b)]:
        print(label,'law, sample size, collective H, direct H, difference, nominal 95% lower and upper limits, collective wins')
        for r in paired(rows):
            print(r['law'],r['N'],*['%.8f'%x for x in (r['H'],r['direct'],r['diff'],r['diff']-r['half'],r['diff']+r['half'])],'%d/%d'%(r['wins'],r['n']))
