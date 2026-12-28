"""Measure calibrated finite-shot performance on the same 16 large-dimensional draws."""
from pathlib import Path
import json,time
import numpy as np
import large,memory
from correction import Calibration
def run():
    rows=json.loads(Path('large.json').read_text());out=[];cal=Calibration(34)
    print('minimum calibration slope',cal.slope,flush=True)
    for r in rows:
        seed=r['seed'];rng=np.random.default_rng(seed)
        law=r['law'];X=large.sample(law,4096,rng);q=rng.random((1024,large.D))
        start=time.perf_counter_ns()
        m=memory.fit(X,2,'shots',rng=seed+26,calibration=cal)
        assert np.isfinite(m.pdf(q)).all()
        ms=(time.perf_counter_ns()-start)*1e-6
        h,se=large.H(law,m,seed+700)
        out.append(dict(seed=seed,law=law,H=h,SE=se,ms=ms,size=m.size,resources=m.resources))
        Path('wide_corrected.json').write_text(json.dumps(out,indent=1))
        print(law,seed,h,flush=True)
    summarize(out)
def summarize(out):
    for law in ['tree','two']:
        z=[r for r in out if r['law']==law]
        print(law,'H',np.mean([x['H'] for x in z]),'max se',max(x['SE'] for x in z),'median ms',np.median([x['ms'] for x in z]))
if __name__=='__main__':run()
