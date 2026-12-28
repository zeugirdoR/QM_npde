"""Separate classical baseline combining fitted marginal shrinkage and a root step."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys,json
import numpy as np
import calibrate as cal,many,truth,study
LAM=np.array([0,.0001,.00025,.0005,.00075,.001,.0015,.002,.0025,.003,.0035,.004,.005,.006,.008,.01,.012,.015,.02,.025,.03,.04,.06,.1,.15,.25,.5,1.])
ET=np.array(cal.ETA)
def apply(p,k,eta,lam):
    return (1-lam)*many.tangent(p,k,eta)+lam*many.product(p,k)
def job(r):
    name=r['case'];_,d,b=next(x for x in truth.CASES if x[0]==name)
    f=many.fit(truth.data(name,many.Grid(d,b),r['n'],r['seed']),b)
    p=f.p;D,F,T,mu=many.components(p,f.k)
    w=np.load('weights_'+name+'.npy').mean(0)
    a=(np.sqrt(p)+ET[:,None]*T)**2;a/=a.sum(1)[:,None]
    return np.column_stack([np.sqrt(np.maximum(0.,1-np.sqrt((1-L)*a+L*many.product(p,f.k))@w)) for L in LAM])
if __name__=='__main__':
    if '--read' in sys.argv:values=np.load('combo_dev.npy')
    else:
        with ProcessPoolExecutor(max_workers=8) as pool:values=np.stack(list(pool.map(job,cal.develop())))
    risk=values.mean(0);i,j=np.unravel_index(risk.argmin(),risk.shape)
    cfg=[ET[i],LAM[j]]
    print('Classical root step and marginal weight',cfg,'mean H',risk[i,j])
    if '--save' in sys.argv:
        Path('combo.json').write_text(json.dumps(cfg));np.save('combo_dev.npy',values)
    else:
        assert cfg==study.read('combo.json');np.testing.assert_allclose(values,np.load('combo_dev.npy'),atol=1e-10,rtol=0)
