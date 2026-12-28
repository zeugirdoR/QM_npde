"""Gate-level replay of ALL validation and output circuits of the first real-size fit."""
import numpy as np,json
from pathlib import Path
import driver,check,circuit,truth,transient as tr
from roots import Grid
from results import read
class ReplayGates:
    def __init__(self,seed):
        self.rng=np.random.default_rng(seed+7);self.max_error=0.;self.ancilla=0.
        self.log=[];self.cx=0;self.ccx=0;self.out=None
    def __call__(self,g,seq,payload,shots):
        program=list(circuit.qasm(g,payload))
        hist,v=check.simulate(program)
        ref=tr.propagate(g,seq)
        self.max_error=max(self.max_error,float(max(abs(ref-v[:g.M]))))
        self.ancilla=max(self.ancilla,float(np.linalg.norm(v[g.M:])))
        self.out=program
        self.cx+=shots*sum(s.startswith('cx ') for s in program)
        self.ccx+=shots*sum(s.startswith('ccx ') for s in program)
        batch=self.rng.multinomial(shots,hist/hist.sum())
        self.log.append(dict(pulses=len(seq),raw=batch.tolist()))
        return batch

def run():
    example=read()[0];seed=example['seed'];g=Grid(example['d'],example['bits'])
    X=truth.data(example['law'],g,example['N'],seed)
    replay=ReplayGates(seed)
    p,info=driver.run(g,X,replay)
    print('Total shots, jobs, emitted CX executions, CCX executions',info['shots'],len(replay.log),replay.cx,replay.ccx)
    print('Maximum signed amplitude error and scratch norm',replay.max_error,replay.ancilla)
    print('Chosen program',info['rule'],'final shots',sum(replay.log[-1]['raw']))
    assert replay.max_error<5.e-11 and replay.ancilla<5.e-11
    assert replay.cx==example['resource']['cx'] and replay.ccx==example['resource']['ccx']
    assert info['jobs']==example['sampled_info']['jobs']
    assert list(info['rule'])==example['sampled_info']['rule']
    ref=driver.Ideal(np.random.default_rng(seed+7))
    same,_=driver.run(g,X,ref)
    print('Maximum count discrepancy versus the faster simulator',max(abs(r-np.array(s['raw'])).max() for r,s in zip(ref.tape,replay.log)))
    assert np.all(p==same)
    Path('ridge_fit.qasm').write_text('\n'.join(replay.out)+'\n')
    Path('ridge_record.json').write_text(json.dumps(dict(law=example['law'],N=example['N'],seed=seed,log=replay.log,info=info),indent=1))
if __name__=='__main__':run()
