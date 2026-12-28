"""Exact 20-site comparison on the 24 wide records, keeping the same observations."""
import json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import fourmps,amp_tune as tune,amp_cert,study,pairamp as pa
from experiment import H
def job(r):
    _,_,f,W=tune.data(r,20);c=study.read('amp_policy.json')['0']['net']
    p=pa.full(*f.setting(c[0],c[1:]))[0];G=pa.moments(p)[pa.xor(f.n)]
    q=f.decode(G)
    rec=dict(case=r['case'],seed=r['seed'],n=r['n'],H=float(np.sqrt(max(0,1-np.sqrt(q)@W.mean(0)))))
    for chi in (8,16,24,48):
        A,d=fourmps.solve(*f.circuit(c),chi)
        loss=H(q,f.decode(A))
        bound=min(1.,2*np.sqrt(f.E.sum()))*amp_cert.bound(f.n,d)
        assert loss<bound+1.e-10
        rec[str(chi)]=[float(abs(A-G).max()),loss,bound]
    return rec
def report(rows):
    for chi in (8,16,24,48):
        v=np.array([r[str(chi)] for r in rows])
        print(chi,'maximum moment error, mean H discrepancy, maximum H discrepancy, largest H bound',v[:,0].max(),v[:,1].mean(),v[:,1].max(),v[:,2].max())
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('amp_bridge.json'));sys.exit()
    with ProcessPoolExecutor(5) as pool:rows=list(pool.map(job,study.read('amp_wide.json')))
    report(rows)
    if '--save' in sys.argv:Path('amp_bridge.json').write_text(json.dumps(rows))
    else:
        for r,t in zip(rows,study.read('amp_bridge.json'),strict=True):
            assert r['seed']==t['seed'] and abs(r['H']-t['H'])<1.e-9
            for k in ('8','16','24','48'):np.testing.assert_allclose(r[k],t[k],atol=1.e-8,rtol=0)
