"""Construct all conditionally mapped parity-channel circuits. Python 3.10+."""
from pathlib import Path
import json, hashlib
from itertools import product

HERE = Path(__file__).resolve().parent

def program(plus, minus, sign, tag):
    if sign not in (1,-1) or tag not in (0,1):raise ValueError("Invalid sign or dephasing flag")
    if plus not in range(16) or minus not in range(16) or plus.bit_count()%2 or not minus.bit_count()%2:
        raise ValueError("Require one four-bit candidate from each parity sector")
    v=['OPENQASM 2.0;', 'include "qelib1.inc";', 'qreg q[9];', 'creg out[4];', 'h q[0];']
    v.extend(f'cx q[{j}],q[{j+1}];' for j in range(3))
    if sign<0:v.append('z q[0];')
    if tag:v.append('z q[3];')
    v.extend(f'h q[{j}];' for j in range(4))
    v.extend(f'cx q[{j}],q[4];' for j in range(4))
    v.extend(f'x q[{5+j}];' for j in range(4) if plus>>j&1)
    v.extend(f'cx q[4],q[{5+j}];' for j in range(4) if (plus^minus)>>j&1)
    v.extend(f'measure q[{5+j}] -> out[{j}];' for j in range(4))
    return '\n'.join(v)+'\n'

def build():
    plus={3:3/4,12:1/4};minus={1:1/4,14:3/4}
    manifest=dict(training_rows=[0,3,12,1], pilot={3:.45,12:.15,1:.10,14:.30}, width=9,
                  prediction={}, programs=[])
    for k,even in [('coherent',.75),('dephased',.5)]:
        manifest['prediction'][k]=[even*plus.get(j,0)+(1-even)*minus.get(j,0) for j in range(16)]
    for a,c,z,tag in product(plus,minus,(1,-1),(0,1)):
        name=f"p{a:02d}_m{c:02d}_{'pos' if z>0 else 'neg'}_z{tag}.qasm"
        raw=program(a,c,z,tag).encode('ascii')
        (HERE/name).write_bytes(raw)
        counts=dict(h=5,x=a.bit_count(),z=int(z<0)+tag,cx=7+(a^c).bit_count(),measure=4)
        record=dict(file=name,plus=a,minus=c,row_sign=z,tag=tag,gates=counts,
                    sha256=hashlib.sha256(raw).hexdigest())
        manifest['programs'].append(record)
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':build()
