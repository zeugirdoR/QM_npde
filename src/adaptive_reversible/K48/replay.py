"""Offline replay. No hardware communication or need for an IBM account."""
from pathlib import Path
import numpy as np
import json
from freezer import check, sha
from timedfit import read_counts,probs
from source_process import records
import classic,fit,score
load=score.load
assert all(sha(k)==v for k,v in load('locked')['sha256'].items())
d=load('run')
assert d['done'] and check()==d['commitment']
f=fit.pilot(d['jobs']['pilot']['counts']['pilot'])
assert [v['edge'] for v in f]==[v['edge'] for v in d['fits']]
def dev(f,g):
 return np.max(np.abs(np.asarray(f)-np.asarray(g)))
fit_error=dev([x['alpha'] for x in f],[x['alpha'] for x in d['fits']])
print('max refit alpha deviation',fit_error)
assert fit_error<2.e-5
results=fit.decode(d['fits'],d['jobs']['refine']['counts'])
pp=np.array([e['psi_projected'] for e in results])**2
err=dev(pp,load('quantum')['p'])
print('refit probability discrepancy using actual bound pilot',err)
assert err<2.e-5
cnt=read_counts(records())
direct=sum(np.asarray(d['jobs'][s]['direct']) for s in ('pilot','refine')).sum(1)
for n,fun in [('empirical',classic.empirical),('bic',classic.bic),('bayes',classic.bayes)]:
 assert np.array_equal(cnt,load('ideal')['first'][n]['counts'])
 assert np.all(direct.sum(1)==30000)
 assert dev(probs(fun,cnt),load('ideal')['first'][n]['p'])<1.e-9
 assert dev(probs(fun,direct),load('direct')['methods'][n]['p'])<1.e-9
summ=score.calc(False)
for k,v in summ['scores'].items():assert abs(v['H']['mean']-load('scores')['scores'][k]['H']['mean'])<1.e-10
print('PASS: commitments, first-stage and final fits, primary estimators and mean H')
