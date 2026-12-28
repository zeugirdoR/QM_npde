"""Train and export the 4+4 ridge ladder. Verify the serialized elementary gates."""
import json
from pathlib import Path
import sys
from collections import Counter
import learn_ladder as model
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from interpret import simulate,parse

def wires(p,j,m):
    if p=='XX':return [j,j+m]
    if p=='ZZ':return [j,j+1]
    return [j]

def compile_pulse(record):
    p=record['pauli']
    x=record['wires']
    angle=2*record['theta_radians']
    u=f'u1({angle:.19f}) q[{x[-1]}];'
    if p=='Y':return [f'ry({angle:.19f}) q[{x[0]}];']
    if p=='Z':return [u]
    assert p in ('XX','ZZ')
    basis=[f'h q[{j}];' for j in x] if p=='XX' else []
    cx=f'cx q[{x[0]}],q[{x[1]}];'
    return basis+[cx,u,cx]+basis[::-1]

def export():
    m=4
    f,folds=model.data(m,'ridge')
    ladder=model.Ladder(m,model.ROUNDS)
    psi,angles,history=ladder.train(model.targets(folds))
    answer=ladder.root(psi)**2
    records=[dict(index=i,period=i//(7*m-2),pauli=p,wires=wires(p,j,m),theta_radians=float(t))
             for i,((p,j),t) in enumerate(zip(ladder.seq,angles))]
    payload=dict(law='ridge',normalization='exp(-i theta_radians P)',alpha=model.ALPHA,
                 beta=model.BETA,training_sweeps=model.STEPS,periods=model.ROUNDS,
                 environment=list(range(m)),signal=list(range(m,2*m)),
                 ordering='zero-based indices, chronological pulse order, low signal bit first',
                 training_folds=folds.tolist(),action=history.tolist(),
                 signal_probabilities=answer.tolist(),pulses=records)
    path=HERE/'ladder_couplings.json'
    path.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
    stored=json.loads(path.read_text())
    lines=['OPENQASM 2.0;','include "qelib1.inc";',f'qreg q[{2*m}];',f'creg c[{m}];']
    lines.extend(f'h q[{j}];' for j in stored['signal'])
    for record in stored['pulses']:lines.extend(compile_pulse(record))
    lines.extend(f'measure q[{j}] -> c[{i}];' for i,j in enumerate(stored['signal']))
    path=HERE/'learned_ladder_8q.qasm'
    path.write_text('\n'.join(lines)+'\n')
    serialized=path.read_text().splitlines()
    n,gates,read=parse(serialized)
    assert n==2*m and read==stored['signal']
    out,v=simulate(serialized)
    # u1(2theta)=exp(i theta) exp(-i theta Z). Count this phase once per Z, ZZ, XX.
    phase=sum(x['theta_radians'] for x in stored['pulses'] if x['pauli']!='Y')
    err=float(np.max(abs(out-answer)))
    state_err=float(np.max(abs(v-psi*np.exp(1j*phase))))
    assert err<1.e-12 and state_err<1.e-12 and abs(out.sum()-1)<1.e-12
    print('Trained ridge ladder, signal and environment qubits',m,m)
    print('Chronological Pauli pulses',len(records),'elementary gates',len(gates))
    print('Gate counts',sorted(Counter(x[0] for x in gates).items()))
    print('Signal wires measured in this order',read)
    print('Unconditional signal mass %.16g'%out.sum())
    print('Max signal probability error %.8g'%err)
    print('Max complex amplitude error after known global phase %.8g'%state_err)
    print('Cell Hellinger distance %.10g'%model.H(f,out))
if __name__=='__main__':export()
