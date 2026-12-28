"""Cross-study checks and paired Hellinger comparisons."""
import json
import numpy as np
from compare import interval
from pathlib import Path
def read(key):return json.loads(Path(key+'.json').read_text())
a,b=read('compare');w=read('routed');orig=read('wide');c=read('correction');tm=read('runtime')
assert [len(r) for r in (a,b,w,orig,c,tm)]==[72,144,72,72,72,12]
assert len(set(r['seed'] for r in a+b+c))==288
for r,s,t in zip(a,w,orig):
    assert r['seed']==s['seed']==t['seed'] and r['case']==s['case']==t['case'] and r['n']==s['n']==t['n']
    assert np.allclose(r['res']['selector'],s['res']['select'],rtol=0,atol=1.e-11)
    assert np.allclose(r['res']['jeff'],s['res']['pilot'],rtol=0,atol=1.e-11)
    assert abs(s['mass']['old']-t['res']['wide'][3])<1.e-10
for r in tm:
    assert r['seed'] in {v['seed'] for v in a}
    for m in r['count'].values():assert m['work']==sum(m['counts'].values())*r['shots']
print('288 different samples. All shared data and controls matched.')
def describe(k,y,z):
    x=np.array(y)-np.array(z)
    print(k,interval(x),'wins',sum(x<0),'ties',sum(x==0),'losses',sum(x>0))
def data(rows,k,j):return [r['res'][k][j] for r in rows]
old=data(orig,'wide',1)
print('previous multiscale (other budget)',np.mean(old))
for k in ('old_sum','old_routed','root_routed','root_marg'):
    describe(k+' vs previous multiscale',data(w,k,1),old)
    describe(k+' vs selection',data(w,k,1),data(w,'select',0))
describe('joint vs ordinary marginal on same root',data(w,'root_routed',1),data(w,'root_marg',1))
describe('joint vs root pilot, exact',data(w,'root_routed',0),data(w,'pilot',0))
for name,rows in [('matched',a),('fresh',b)]:
    z=data(rows,'selector',0)
    print(name)
    for k in ('tuned','tuned_shots'):
        describe(k+' oracle readout',data(rows,k,0),z)
        describe(k+' 16D readout',data(rows,k,1),z)
    deploy=[r['res']['selector'][0] if r['finite']=='base' else r['res']['tuned_shots'][1] for r in rows]
    print('Skipping final resampling for no interaction',np.mean(deploy))
    describe('skipping shots vs classical',deploy,z)
    describe('matched 16D pilot against tuned',data(rows,'tuned_shots',1),data(rows,'selector',1))
