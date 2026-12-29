"""Illustrative errors on one archived seven-qubit input. No online access."""
import os
os.environ.update(QISKIT_NUM_PROCS='1',RAYON_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import json,sys
from pathlib import Path
from qiskit import qasm2,transpile
from qiskit.quantum_info import Statevector
from qiskit_ibm_runtime.fake_provider import FakeMiami,FakeFez
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
import numpy as np
demo=Path(sys.argv[1]).resolve()/'examples/three_sample'
sys.path.insert(0,str(demo))
from decode import estimate
q=qasm2.load(demo/'threefold.qasm')
ref=json.loads((demo/'reference.json').read_text())
ideal=Statevector.from_instruction(q.remove_final_measurements(inplace=False)).probabilities()
def decode(freq):
    return np.array(estimate({format(i,'07b'):float(x) for i,x in enumerate(freq)},ref)['mass'])
goal=decode(ideal)
assert np.max(abs(goal-ref['exact']['mass']))<1.e-11
def H(x,y):
    return float(np.linalg.norm(np.sqrt(x)-np.sqrt(y))/np.sqrt(2))
def record(name,law):
    print(name,'H(word,ideal word)',round(H(law,ideal),6),'H(decoded,ideal decoded)',round(H(decode(law),goal),6))
    for shots in [64,1024]:
        rng=np.random.default_rng(4486)
        h=[H(decode(vals),goal) for vals in rng.multinomial(shots,law/law.sum(),size=600)]
        print(shots, 'shots, mean H(decoded,ideal decoded)',round(np.mean(h),6),'MCSE',round(float(np.std(h,ddof=1)/np.sqrt(len(h))),6))
record('ideal',ideal)
for b in (FakeMiami(),FakeFez()):
    isa=transpile(q,b,optimization_level=3,seed_transpiler=14)
    assert len(set(w for ins in isa.data for w in ins.qubits))<=9
    sim=AerSimulator(method='density_matrix',noise_model=NoiseModel.from_backend(b),enable_truncation=True,max_parallel_threads=1)
    counts=sim.run(isa,shots=262144,seed_simulator=408).result().get_counts()
    assert sum(counts.values())==262144
    noisy=np.array([counts.get(format(i,'07b'),0) for i in range(128)])/262144.
    print(isa.count_ops(),len(counts))
    record(b.name,noisy)
