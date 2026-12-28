"""Cross-check every unique data identifier and matched comparisons."""
from pathlib import Path
import json
from collections import Counter
import numpy as np
from trials import interval,col
def load(k):return json.loads(Path(k+'.json').read_text())
m,f=load('trials');w=load('wide_echo');c=load('confirm');t=load('runtime')
assert list(map(len,[m,f,w,c,t]))==[72,144,72,576,12]
assert len(set(x['seed'] for x in m+f+c))==792
assert set(x['seed'] for x in t)<=set(x['seed'] for x in m)
for r,z in zip(m,w):
    assert all(r[k]==z[k] for k in ('seed','n','case'))
    for a,b in [('root_base','pilot'),('sel_base','selector')]:
        assert all(abs(i-j)<1.e-10 for i,j in zip(r['res'][a],z['res'][b]))
    assert abs(z['mass']['reflect']-z['mass']['shrink'])<1.e-10
for r in t:
    for z in r['count'].values():assert sum(z['counts'].values())*r['shots']==z['work']
def stats(tag,a,b):
    x=np.asarray(a)-np.asarray(b);print(tag,'mean, interval',interval(x),'wins ties losses',sum(x<0),sum(x==0),sum(x>0))
print('72 matched, 144 new, 576 independent. 792 unique training samples.')
for tag,z,b,a in [('AB',m,'raw_AB','root_reflected'),('multiscale',w,'raw_wide','reflect')]:
    for j in [0,1]:
        stats(tag+' '+str(j)+' vs original',col(z,a,j),col(z,b,j))
        stats(tag+' '+str(j)+' vs exact selector',col(z,a,j),col(m,'sel_base',0))
        stats(tag+' '+str(j)+' vs uncoupled',col(z,a,j),col(m,'root_base',j))
for k in ['ideal','shots']:
    stats('144 '+k+' exact final vs selector',col(f,k,0),col(f,'sel_base',0))
    stats('144 '+k+' 16D final vs selector',col(f,k,1),col(f,'sel_base',0))
a=np.asarray([r['H'] for r in c]);assert len(c)==576
print('576 chosen strengths with exact probabilities',Counter(r['ideal'] for r in c))
for k in range(1,5):stats('576 paired, unstratified '+str(k),a[:,k],a[:,0])

at=load('adaptive_time')
assert len(at)==12 and {r['seed'] for r in at}<={r['seed'] for r in c}
for r in at:
    case=next(x for x in c if x['seed']==r['seed'])
    assert r['exact']==case['ideal']
    assert len(r['jobs'])==6 and r['work']==sum(sum(x['counts'].values()) for x in r['jobs'])*r['shots']//6
print('Adaptive timing sample identities, exact validation decisions and six-job inventories verified.')
