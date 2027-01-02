"""Optional read-only IBM recheck. Requires an authorized Open Plan account."""
import logging,json
from pathlib import Path
import numpy as np
from qiskit_ibm_runtime import QiskitRuntimeService
from freezer import check,save
import adaptive_magnifier as a
logging.disable(logging.CRITICAL)
def audit():
 d=json.loads(Path('run.json').read_text())
 assert d['done']
 s=QiskitRuntimeService(name='droplet-open')
 assert [q['plan'] for q in s.instances() if q['crn']==s.active_instance()]==['open']
 out={}
 for tag,r in d['jobs'].items():
    j=s.job(r['job'])
    assert j.backend().name=='ibm_kingston' and str(j.status()).endswith('DONE') and check() in j.tags and 'K48-'+tag in j.tags
    rr=j.result()
    assert len(rr)==len(r['entries'])
    us=j.metrics()['usage']
    assert float(us.get('qpu_charge_time_seconds',us.get('quantum_seconds')))==r['charge']
    if tag=='scout':
        cc=a.split_parallel_counts(rr[0].data.meas.get_counts(),14)
        assert np.array_equal(cc,r['counts'])
        assert np.all(cc.sum(1)==5000)
        n=5000
    else:
        v={k:np.zeros_like(x) for k,x in r['counts'].items()}
        z=np.zeros_like(r['direct']);n=0
        for b,e in zip(rr,r['entries'],strict=True):
            for h,i in enumerate(e['idx']):
                c=b.data.meas.get_counts(h);t=b.data.direct.get_counts(h)
                assert sum(c.values())==sum(t.values())==125
                v[e['kind']][i]+=a.split_parallel_counts(c,4)
                z[i]+=a.split_parallel_counts(t,10)
                n+=125
        for k,val in v.items():assert np.array_equal(val,r['counts'][k])
        assert np.array_equal(z,r['direct'])
    out[tag]=dict(job=r['job'],backend=j.backend().name,status=str(j.status()),verified_digest=check(),PUBs=len(rr),rounds=n,quantum_seconds=r['charge'],all_marginals_match=True)
    print(tag,'verified',len(rr),'PUBs,',n,'rounds',flush=True)
 save('readback.json',out)
if __name__=='__main__':
 try:audit()
 except Exception as exc:
    print('Readback failed:',type(exc).__name__);raise SystemExit(1)
