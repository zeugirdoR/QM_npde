"""Lock all primary estimates before releasing truth for scoring. No hardware I/O."""
from pathlib import Path
import numpy as np,json,time
import classic
from freezer import save,check,utc,sha
from timedfit import probs
def close():
 d=json.loads(Path('run.json').read_text())
 assert d['done'] and d['commitment']==check() and d['estimate_sha']==sha('quantum.json')
 assert not Path('locked.json').exists()
 ideal=json.loads(Path('ideal.json').read_text())
 assert ideal['commitment']==d['commitment']
 tic=time.perf_counter()
 x=sum(np.asarray(d['jobs'][s]['direct']) for s in ('pilot','refine'))
 assert x.shape==(48,10,8) and np.all(x.sum(2)==3000)
 x=x.sum(1)
 agg=time.perf_counter()-tic
 output=dict(aggregate_s=agg,counts=x.tolist(),methods={})
 for name in ('empirical','bic','bayes'):
  tic=time.perf_counter()
  p=probs(getattr(classic,name),x)
  output['methods'][name]={'fit_s':time.perf_counter()-tic,'p':p.tolist()}
 save('direct.json',output)
 paths=['ideal.json','direct.json','quantum.json','run.json','benchmark.py','source_process.py','timedfit.py','finish.py','live.py','available.py','freeze.json']
 if Path('geometric.json').exists():paths += ['geometric.json','extra_fit.py','extra/method.py']
 save('locked.json',{'utc':utc(),'sha256':{p:sha(p) for p in paths}})
 print('primary files locked',sha('locked.json'))
if __name__=='__main__':close()
