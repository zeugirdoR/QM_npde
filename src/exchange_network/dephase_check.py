"""Sensitivity check. Tune stochastic exchange probabilities with both d and sqrt(d) scales."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys,json
import numpy as np
import network as nw,study,truth,trials,mesh,calibrate,experiment as exp
GRID=[(a,b,t) for t in (1.,.5) for a,b in calibrate.POS]
def schedule(d,pol):
    a,b,t=pol;return np.tile([a/d**t,b/d**t],d)
def data(row):
    name=row['case'];_,d,b=next(z for z in trials.CASES if z[0]==name)
    X,W=trials.sample(name,nw.Grid(d,b),row['n'],row['seed'])
    N=nw.fit(X,b)
    return N.X,d,W.mean(0)
def dev(row):
    X,d,w=data(row);P=X**2
    weights=nw.random_weights(np.stack([schedule(d,k) for k in GRID]))
    def score(Q):return np.sqrt(np.maximum(0.,1-np.sqrt(np.maximum(0.,weights@Q))@w))
    star=score(P)
    for i,j,a in mesh.schedule(np.zeros(2*d)):
        v=np.sin(a)**2*(P[j]-P[i]);P[i]+=v;P[j]-=v
    return np.stack([star,score(P)])
def test(job):
    key,r,pol=job
    X,d,w=data(r);t=schedule(d,pol)
    q=nw.random_weights(t)[0]@(X**2) if key=='net' else mesh.dephased(X,mesh.schedule(t))
    h=np.sqrt(max(0.,1-np.sqrt(q)@w))
    return dict(case=r['case'],n=r['n'],seed=r['seed'],res={key:r['res'][key],'stochastic':h,'uniform':r['res'].get('uniform',h)})
def report(result):
    for key in ('net','mesh'):
        print(key,result[key]['policy'],result[key]['development_H'])
        for stress in (False,True):
            w=[r for r in result[key]['rows'] if r['case'].startswith('sign')==stress]
            print('sign' if stress else 'ordinary',len(w),exp.average(w,'stochastic'),exp.comp(w,key,'stochastic'))
            if key=='net':print('fixed 50%',exp.average(w,'uniform'),exp.comp(w,key,'uniform'))
def main():
    if '--read' in sys.argv:return report(study.read('dephase_check.json'))
    with ProcessPoolExecutor(7) as pool:
        h=np.mean(list(pool.map(dev,study.read('development.json')[::6])),axis=0)
        result={}
        for key,x in zip(('net','mesh'),h):
            pol=GRID[np.argmin(x)]
            rows=study.read(key+'_results.json')
            val=list(pool.map(test,[(key,r,pol) for r in rows],chunksize=4))
            result[key]=dict(policy=pol,development_H=min(x),rows=val)
    report(result)
    if '--save' in sys.argv:Path('dephase_check.json').write_text(json.dumps(result))
    else:
        orig=study.read('dephase_check.json')
        for k,r in result.items():
            assert all(abs(a['res']['stochastic']-b['res']['stochastic'])<1.e-9 for a,b in zip(r['rows'],orig[k]['rows'],strict=True))
if __name__=='__main__':main()
