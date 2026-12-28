"""Verify consistency of the supplied records and assess paired confirmation data."""
from pathlib import Path
import json
import numpy as np
from results import read,vec,interval
import confirm,readout
r=read()
a=[x for x in r if x['cohort']=='main']
b=json.loads(Path('confirmation.json').read_text())
s=json.loads(Path('readout.json').read_text())
assert len(a)==len(s)==256 and len(b)==512
assert len(set(x['seed'] for x in r+b))==832
for z in a+b:
    assert abs(z['scores']['ordered']['H']-z['scores']['shortcut']['H'])<1.e-10
    for key,values in z['clocks'].items():
        assert len(values)==3 and abs(np.median(values)-z['scores'][key]['ms'])<1.e-10
for z in r:
    info=z['sampled_info'];m=z['d']*z['bits']
    assert info['shots']==65536*len(info['jobs'])
    assert z['resource']['cx']==2*((1<<m)-1)*sum(info['jobs'])*65536
    assert z['scores']['host']['H']==z['scores']['sampled']['H']
print('Primary, stress and replication seeds are distinct. Angle and resource records consistent.')
confirm.summary(b)
readout.summarize(s,r)
