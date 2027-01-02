"""Exploratory method outside primary panel, separately timed before scoring."""
import numpy as np,json,time
from pathlib import Path
from extra.method import median
from freezer import save,utc,sha
from source_process import records
from timedfit import read_counts,probs
assert not Path('scores.json').exists()
ideal=json.loads(Path('ideal.json').read_text())['first']['bayes']
r=[]
for _ in range(5):
 t=time.perf_counter()
 data=records()
 t1=time.perf_counter()
 counts=read_counts(data)
 p=probs(median,counts)
 t2=time.perf_counter()
 assert counts.tolist()==ideal['counts']
 r.append([t2-t,t2-t1])
u,info=median(counts,power=14,seed=774366,diagnostics=True)
assert np.allclose(p.sum(1),1)
out=dict(utc=utc(),method_sha=sha('extra/method.py'),estimates=p.tolist(),warm_s=r,median_s=np.median(r,0).tolist(),max_H_change=float(np.max(np.linalg.norm(np.sqrt(p)-u,axis=1)/np.sqrt(2))),min_ESS=float(np.min(info[:,2])))
save('geometric.json',out)
print('exploratory locked',sha('geometric.json'),out['median_s'],out['max_H_change'])
