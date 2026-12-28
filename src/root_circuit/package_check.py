"""Read-only checks on the retained physics and statistical outputs."""
from pathlib import Path
import json
import numpy as np
from roots import simulate,emit
reports=json.loads(Path('trials.json').read_text())
fresh=json.loads(Path('fresh.json').read_text())
assert len(reports)==128 and len(fresh)==32
for entry in reports:
    r=entry['scores']
    assert r['feedback']['H']>r['walsh']['H']
    assert r['feedback']['total_shots']==65536*r['feedback']['batches']
    assert r['feedback']['amp_error']<1e-12
    for row in r.values():
        assert 0<=row['H']<=1 and abs(row['H']**2-row['H2'])<1e-13
for mode in ('exact','feedback'):
    gates=json.loads(Path(mode+'_pulses.json').read_text())
    qasm=Path(mode+'_chain.qasm').read_text()
    assert emit(12,gates)==qasm
    psi=simulate(qasm)
    assert min(psi)>0 and abs(psi@psi-1)<1e-12
print('Both compiled examples are normalized with positive amplitudes.')
print('Measurement-driven fits with noncommuting pairs',sum(x['scores']['feedback']['noncommuting']>0 for x in reports))
print('Comparison against original Walsh with lower H and time',sum(r['scores']['feedback']['ms']<r['scores']['walsh']['ms'] and r['scores']['feedback']['H']<r['scores']['walsh']['H'] for r in reports))
