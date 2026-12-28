"""Additional independent comparison decided after seeing the main result.
The two estimators, truth rules, dimensions, laws and sample sizes stay frozen.
"""
import numpy as np
from math import sqrt
from pathlib import Path
from scipy.stats import t
from concurrent.futures import ProcessPoolExecutor
import os,json
import study,collective,challenger
from roots import Grid

def run_one(job):
    law,d,b,N,seed,truth=job
    g=Grid(d,b)
    X=study.data(law,g,N,seed)
    p=collective.fit(g,X);q=challenger.fit(g,X)
    return [law,N,seed,study.assess(p,truth)['H'],study.assess(q,truth)['H']]

def stats(rows):
    delta=[]
    for law,_,_ in study.CASES[:4]:
        for N in study.SIZES:
            z=np.array([a[3]-a[4] for a in rows if a[0]==law and a[1]==N])
            delta.append(z)
            print(law,N,'collective minus direct, SE and wins',z.mean(),z.std(ddof=1)/sqrt(len(z)),sum(z<0))
    v=np.array([a.var(ddof=1)/len(a) for a in delta]);mu=np.mean([a.mean() for a in delta])
    df=v.sum()**2/sum(x**2/(len(z)-1) for z,x in zip(delta,v))
    hw=t.ppf(.975,df)*sqrt(v.sum())/len(v)
    print('Replication fits',len(rows),'means collective, direct',np.mean([r[3] for r in rows]),np.mean([r[4] for r in rows]))
    print('Difference and nominal 95% limits',mu,mu-hw,mu+hw,'wins',sum(np.concatenate(delta)<0))
def run():
    rows=[]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('JOBS',4))) as exe:
        for j,(law,d,b) in enumerate(study.CASES[:4]):
            w=study.continuous_weights(law,Grid(d,b))
            jobs=[(law,d,b,N,70000000+1000000*j+N+rep*100,w) for N in study.SIZES for rep in range(64)]
            rows.extend(exe.map(run_one,jobs,chunksize=2))
            print('Completed',len(rows),flush=True)
    Path('replication.json').write_text(json.dumps(rows))
    stats(rows)
if __name__=='__main__':run()
