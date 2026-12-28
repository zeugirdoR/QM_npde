"""Calibrate dimension-dependent cycles on the original separate development split."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys,json
import numpy as np
import calibrate as cal,many,truth,study,combo,hierarchy as hh
def job(r):
    name=r['case'];_,d,b=next(x for x in truth.CASES if x[0]==name)
    f=many.fit(truth.data(name,many.Grid(d,b),r['n'],r['seed']),b)
    p=f.p;D,F,T,mu=hh.terms(p,f.k,hh.order(f.g))
    w=np.load('weights_'+name+'.npy').mean(0)
    a=(np.sqrt(p)+combo.ET[:,None]*T)**2;a/=a.sum(1)[:,None]
    H=lambda q:np.sqrt(np.maximum(0.,1-np.sqrt(np.maximum(q,0))@w))
    return [H(p+b*D+c*F) for b,c in [many.coeff(*z) for z in cal.PAIRS]],np.column_stack([H((1-L)*a+L*many.product(p,f.k)) for L in combo.LAM])
if __name__=='__main__':
    if '--read' in sys.argv:values=np.load('cycle_calibration.npz')
    else:
        with ProcessPoolExecutor(max_workers=8) as pool:results=list(pool.map(job,cal.develop()))
        values=dict(zip(('coherent','combined'),[np.stack(v) for v in zip(*results)]))
    q=values['coherent'].mean(0);risk=values['combined'].mean(0);i,j=np.unravel_index(risk.argmin(),risk.shape)
    cfg=dict(coherent=cal.PAIRS[np.argmin(q)],combined=[combo.ET[i],combo.LAM[j]],dephased=study.read('frozen.json')['dephased'])
    print(cfg,'coherent',min(q),'combined',risk[i,j])
    if '--save' in sys.argv:
        Path('cycle_config.json').write_text(json.dumps(cfg,indent=2));np.savez('cycle_calibration.npz',**values)
    else:
        assert json.loads(json.dumps(cfg))==study.read('cycle_config.json')
        for k in values:np.testing.assert_allclose(values[k],np.load('cycle_calibration.npz')[k],atol=1.e-10,rtol=0)
