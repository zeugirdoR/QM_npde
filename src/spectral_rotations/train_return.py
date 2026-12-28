"""Calibrate the environment-return control and a second-order classical comparator."""
from pathlib import Path
import sys,json,numpy as np
from concurrent.futures import ProcessPoolExecutor
from train_spin import A,B,PAIRS,sequence,subset
import study,truth,rotations as rot
def job(row):
    name=row['case'];_,d,b=next(v for v in truth.CASES if v[0]==name)
    g=rot.many.Grid(d,b)
    f=rot.fit(truth.data(name,g,row['n'],row['seed']),b)
    w=np.load('weights_'+name+'.npy').mean(0)
    r=f.spectrum();n=rot.length(d)
    values=[r.deph(sequence(d,(a,0.)),'return') for a in A]
    W=np.array([abs(np.exp(2j*t*np.arange(n)).sum())**2 for a,t in PAIRS])
    Y=r.rho@r.X;H=(Y*Y-r.X*(r.rho@Y)).T.ravel()
    gain=np.array([a*a/n for a,t in PAIRS])
    q=r.p+np.outer(gain*W,r.M-r.p)+np.outer(gain*(n*n-W),H)
    q=np.maximum(q,0.);q/=q.sum(1,keepdims=True)
    loss=lambda m:np.sqrt(np.maximum(0.,1-np.sqrt(m)@w))
    return loss(np.stack(values)),loss(q)
if __name__=='__main__':
    if '--read' in sys.argv:saved=np.load('return_calibration.npz')
    else:
        with ProcessPoolExecutor(6) as pool:out=list(pool.map(job,subset()))
        saved={k:np.stack(v) for k,v in zip(['return','small'],zip(*out))}
    cfg={}
    for k,V in saved.items():
        scores=V.mean(0);params=(A if k=='return' else PAIRS)[np.argmin(scores)]
        cfg[k]=params;print(k,params,min(scores))
    if '--save' in sys.argv:
        np.savez_compressed('return_calibration.npz',**saved)
        Path('return_config.json').write_text(json.dumps(cfg))
    else:
        assert json.loads(json.dumps(cfg))==study.read('return_config.json')
        for k,v in saved.items():np.testing.assert_allclose(v,np.load('return_calibration.npz')[k],atol=1e-9,rtol=0)
