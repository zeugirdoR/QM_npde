"""Replay 24 saved OpenQASM 2 programs using the NumPy Ry and CX simulator."""
from pathlib import Path
import json
import numpy as np
from tp_gates import replay,inventory
here=Path(__file__).resolve().parent
def read(name):return json.loads((here/name).read_text())
db=read('rc_fit.json')
for label,v in read('rc_witness.json').items():
    db['rc_witness_'+label+'.qasm']=v
errors=[]
for file,v in db.items():
    program=(here/file).read_text()
    assert inventory(program)==v['gates']
    p=replay(program)
    errors.append(np.max(abs(p-v['probabilities'])))
    print(file,inventory(program),p)
assert len(errors)==24 and max(errors)<1e-11
print(len(errors),'examples, maximum error',max(errors))
