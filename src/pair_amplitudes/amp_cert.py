"""A posteriori truncation estimates grouped by one-way sweeps."""
import numpy as np,sys,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import all_mps,amp_tune as tune,study,pairamp as pa,pair_scale
def bound(n,drop):
    # In a sweep every next truncation preserves the previous retained subspace.
    parts=[*range(n-2,0,-1),n-1]
    assert sum(parts)==len(drop)
    ls=np.log1p(-np.asarray(drop))
    sums=np.add.reduceat(ls,np.r_[0,np.cumsum(parts)[:-1]])
    return min(1.,float(np.sqrt(-np.expm1(.5*sums)).sum()))
def overlap(A,B):
    # Stable evaluation of the norm of the difference after matching global sign.
    f=np.ones((1,1))
    for a,b in zip(A,B):
        f=sum(a[:,i,:].T@f@b[:,i,:] for i in range(2))
    return min(1.,abs(float(f.item())))
def job(row):
    _,_,f,_=tune.data(row,78)
    alpha,edges=f.circuit(study.read('amp_policy.json')['0']['net'])
    A,p=all_mps.propagate(alpha,edges,48)
    s=time.perf_counter()
    B,r=all_mps.propagate(alpha,edges,96)
    ms=(time.perf_counter()-s)*1.e3
    c=min(1.,2*np.sqrt(f.E.sum()));a=bound(78,p);b=bound(78,r)
    diff=np.sqrt(max(0.,1-overlap(A,B)))
    assert diff<=a+b+1.e-9 and c*a<=row['info']['bound48']+1.e-10
    return dict(case=row['case'],n=row['n'],seed=row['seed'],base=c*a,high=c*b,diff=c*diff,
            final=c*min(a,diff+b),ms96=ms,lossgap=row['res']['mps48']-row['res']['matched'])
def verify():
    rng=np.random.default_rng(4983);mx=0.
    for n in range(3,12):
        for k in range(4):
            alpha=rng.uniform(-1,1,n)
            edges=[(i,j,*rng.uniform(-.9,.9,2)) for i,j in pa.rd.ex.pairs(n)]
            A,p=all_mps.propagate(alpha,edges,2**k);B,r=all_mps.propagate(alpha,edges,64)
            v=np.sqrt(max(0.,1-overlap(A,B)));b=bound(n,p)
            if b>=1.e-6:mx=max(mx,v/b)
            assert v<=b+1.e-7
    print('36 overlap checks, largest nontrivial ratio',mx)
def report(rows):
    for case in ['joint','bend','sign12']:
        w=[r for r in rows if r['case']==case]
        print(case,len(w))
        for k in ['base','high','diff','final','ms96','lossgap']:
            v=[r[k] for r in w];print(k,'mean median max',np.mean(v),np.median(v),max(v))
        print('Loss gap from matched control, lower limit after truncation',min(r['lossgap']-r['final'] for r in w))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('amp_cert.json'));sys.exit()
    verify()
    with ProcessPoolExecutor(7) as pool:rows=list(pool.map(job,study.read('amp_wide.json')))
    report(rows)
    if '--save' in sys.argv:Path('amp_cert.json').write_text(json.dumps(rows))
    else:
        for r,s in zip(rows,study.read('amp_cert.json'),strict=True):assert r['seed']==s['seed'] and abs(r['final']-s['final'])<1.e-7
