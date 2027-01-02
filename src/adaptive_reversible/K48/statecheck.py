"""Independent scoring from gate-level source states. No IBM access."""
import numpy as np
import json
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from freezer import bind,check,sha
from score import load
assert check()==load('run')['commitment']
assert all(sha(k)==v for k,v in load('locked')['sha256'].items())
sources=bind()
probs=[]
for v in sources:
 qc=QuantumCircuit(3)
 for j,ang in enumerate(v.alpha):qc.ry(ang,j)
 for i,j in [(0,1),(1,2)]:
    qc.cx(j,i);qc.ry(2*v.theta if v.edge==(i,j) else 0.,i);qc.cx(j,i)
 probs.append(Statevector.from_instruction(qc).probabilities())
p=np.array(probs)
q=load('quantum');ideal=load('ideal')['first'];dc=load('direct')['methods']
preds={'quantum':q['p'],'raw':np.array([r['psi_nonparam'] for r in q['estimates']])**2}
preds.update({k:v['p'] for k,v in ideal.items()})
preds.update({'direct_'+k:v['p'] for k,v in dc.items()})
preds['median']=load('geometric')['estimates']
ref=load('scores')['rows']
for k,u in preds.items():
 assert np.allclose(np.sum(u,1),1)
 # Bhattacharyya form of H, separate from score.py's distance formula.
 h=np.sqrt(np.maximum(0.,1.-np.sqrt(p*u).sum(1)))
 err=max(abs(h-[j[k] for j in ref]))
 assert err<5e-11
 print(k,'mean H',float(h.mean()),'max deviation',float(err))
print('PASS, independently evaluated 48 sources and all output scores')
