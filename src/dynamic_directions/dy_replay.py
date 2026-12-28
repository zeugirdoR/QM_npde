"""Replay all 12 OpenQASM programs in this directory with NumPy."""
from pathlib import Path
import json
import numpy as np
from tp_gates import replay,inventory
here=Path(__file__).resolve().parent
def read(name):return json.loads((here/name).read_text())
db=read('dy_fit.json')
for label,v in read('dy_witness.json').items():
    db['dy_witness_'+label+'.qasm']=dict(mass=v['probabilities'],gates=v['gates'])
errors=[]
for file,v in db.items():
    program=(here/file).read_text()
    assert inventory(program)==v['gates']
    p=replay(program)
    errors.append(np.max(abs(p-v['mass'])))
    print(file,inventory(program),p)
assert len(errors)==12 and max(errors)<1e-11
print(len(errors),'examples, maximum error',max(errors))
