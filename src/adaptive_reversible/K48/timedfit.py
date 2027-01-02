from pathlib import Path
import sys,json,time,hashlib
from time import perf_counter as timer
import numpy as np
import classic
from source_process import records
def read_counts(b):
    obs=np.frombuffer(b,dtype=np.uint8).reshape(48,30000)
    return np.stack([np.bincount(r,minlength=8) for r in obs])
def probs(fn,x):
    p=fn(x)**2
    return p/p.sum(axis=1,keepdims=True)
def once(name):
    fn=getattr(classic,name)
    start=timer()
    buf=records()
    t=timer()
    counts=read_counts(buf)
    g=timer()
    p=probs(fn,counts)
    end=timer()
    assert np.allclose(p.sum(1),1) and np.all(p>=0)
    return dict(source_s=t-start,read_hist_s=g-t,fit_and_output_s=end-g,records_to_output_s=end-t,warm_total_s=end-start,sha256=hashlib.sha256(buf).hexdigest(),counts=counts.tolist(),p=p.tolist())
if __name__=='__main__':
    assert sys.argv[1] in ('empirical','bic','bayes')
    print(json.dumps(once(sys.argv[1]),allow_nan=False))
