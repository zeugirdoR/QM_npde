"""Compile archived programs against two offline IBM snapshots. No account or QPU."""
import os
os.environ['QISKIT_NUM_PROCS']='1'
os.environ['RAYON_NUM_THREADS']='1'
from pathlib import Path
import sys, csv
from zipfile import ZipFile
from qiskit import qasm2, transpile
from qiskit_ibm_runtime.fake_provider import FakeFez,FakeMiami
def programs(root):
    with ZipFile(root/'studies/three_sample.zip') as z:
        for path in ['demo/threefold.qasm']+[f'fitted/chain_{n}.qasm' for n in (256,4096,65536)]:
            yield Path(path).stem, qasm2.loads(z.read(path).decode())
    yield 'demo12',qasm2.load(Path(__file__).with_name('demo12.qasm'))
    for name in ['full_root_17q','full_root_exact','full_root_hellinger']:
        yield name, qasm2.load(root/('studies/'+name+'.qasm'))
def metrics(q):
    two=lambda inst:len(inst.qubits)==2
    return sum(two(i) for i in q.data), q.depth(filter_function=two), q.depth()
if __name__=='__main__':
    src=Path(sys.argv[1])
    writer=csv.writer(sys.stdout)
    writer.writerow('name target seed qubits raw_cx raw_ccx active_wires native_2q two_qubit_depth depth'.split())
    backends=[FakeMiami(),FakeFez()]
    for name,q in programs(src):
        ops=q.count_ops()
        for b in backends:
            for sd in [14,32,75]:
                qc=transpile(q,b,optimization_level=3,seed_transpiler=sd)
                assert all(b.target.instruction_supported(operation_name=ins.operation.name,qargs=tuple(qc.find_bit(w).index for w in ins.qubits)) for ins in qc.data)
                writer.writerow([name,b.name,sd,q.num_qubits,ops.get('cx',0),ops.get('ccx',0),len(set(w for ins in qc.data for w in ins.qubits)),*metrics(qc)])
                sys.stdout.flush()
