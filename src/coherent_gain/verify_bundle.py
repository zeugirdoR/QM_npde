"""Cross-check published summaries and shipped circuits without rerunning the large fits."""
from pathlib import Path
import json,numpy as np
import engines,check
from tasks import draw
from roots import Grid
from gain import train
rows=json.loads(Path('trials.json').read_text())
extra=json.loads(Path('sensitivity.json').read_text())
assert len(rows)==len(extra)==128
assert all(r['seed']==s['seed'] for r,s in zip(rows,extra))
for method,h in [('phase',.21665677),('phase_read',.22886956),('gaussian',.16396882),('walsh',.16849714),('exact',.19707836)]:
    assert abs(np.mean([r['scores'][method]['H'] for r in rows])-h)<1.e-7
assert sum(s['1024']['true_up'] for s in extra)==2032
assert sum(s['1024']['kept'] for s in extra)==2095
assert sum(s['1024']['all_scrambles_up'] for s in extra)==2032
assert sum(r['scores']['phase']['H']<r['scores']['walsh']['H'] for r in rows)==1
assert not any(r['scores']['phase']['H']<min(r['scores'][k]['H'] for k in ('walsh','gaussian')) for r in rows)
for k in ('phase','phase_read'):
    for ref in ('gaussian','walsh'):
        wins=sum(all(r['scores'][k][v]<r['scores'][ref][v] for v in ('H','ms')) for r in rows)
        print(k,'versus',ref,'joint wins on the reference CPU run',wins)
a=json.loads(Path('four_d_fit.json').read_text())
grid=Grid(4,3);X=draw(a['law'],grid,a['N'],np.random.default_rng(a['seed']))
e=engines.Engine('phase',np.random.default_rng(a['seed']+4),1024)
pulses=train(grid,X,e)
assert [list(u) for u in pulses]==a['pulses']
p,v=check.simulate(Path('four_d_fit.qasm').read_text().splitlines())
assert np.max(abs(v-engines.state(grid.m,pulses)))<1.e-12
assert sum(a['readout'])==65536
assert e.ccx+(2*grid.m+1)*e.calls*1023==a['evaluation']['ccx']
print('Reproduced fit, gain accounting and circuit probabilities for',a['seed'])
