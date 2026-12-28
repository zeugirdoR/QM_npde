"""Optional driven open circuit. Retain one phase memory across fresh 10-qubit packets."""
from math import asin,sqrt
import numpy as np
import phase,device

def export(pairs,n,rate=.9):
    if not 0<rate<=1:raise ValueError('Replacement probability must be in (0,1].')
    # 0..9 packet, 10 selector, 11 persistent memory. All start at zero.
    out=['OPENQASM 2.0;','include "qelib1.inc";','qreg q[12];','creg c[1];']
    for k,l in pairs:
        program=phase.export(k,l,n).splitlines()
        assert program[-2]=='h q[9];'
        out+=program[4:-2]
        out+=[f'ry({2*asin(sqrt(rate)):.17e}) q[10];','cx q[9],q[11];','ccx q[10],q[11],q[9];','cx q[9],q[11];']
        out+=[f'reset q[{i}];' for i in range(11)]
    return '\n'.join(out+['h q[11];','measure q[11] -> c[0];'])+'\n'
def simulate(text):
    lines=text.splitlines();assert lines[2]=='qreg q[12];' and lines[-2]=='h q[11];'
    rho=np.diag([1.,0.]).astype(complex);seq=[];resets=0
    def cycle(rho,ops):
        # Spectral mixture on the retained wire. Trace every packet and selector branch.
        w,v=np.linalg.eigh(rho);res=np.zeros((2,2),complex)
        for h in range(2):
            state=np.zeros(1<<12,complex);state[::2048]=v[:,h]
            for op in ops:device.apply(state,op)
            a=state.reshape(2,-1)
            res+=w[h]*(a@a.conj().T)
        assert abs(res.trace()-1)<1.e-11
        return res
    for op in lines[4:-2]:
        if op.startswith('reset'):
            assert op==f'reset q[{resets}];'
            resets+=1
            if resets==11:rho=cycle(rho,seq);seq=[];resets=0
        else:seq.append(op)
    assert not seq and resets==0
    minus=np.array([1.,-1.])/sqrt(2)
    return float((minus@rho@minus).real)
def check(write=True):
    from pathlib import Path
    rng=np.random.default_rng(188230)
    worst=0.
    for rate in (.25,.70,.90,1.):
        for i in range(3):
            q=.5;pairs=rng.integers(17,size=(4,2));n=16+i
            for k,l in pairs:q=(1-rate)*q+rate*phase.single(k,l,n)
            s=export(pairs,n,rate)
            worst=max(worst,abs(simulate(s)-q))
            if rate==.9 and i==0:
                f=Path('demo/retained_12q.qasm')
                if write:f.write_text(s)
                else:assert s==f.read_text()
    print('12 retained-memory circuits with four injections. Maximum error',worst)
    assert worst<1.e-12
if __name__=='__main__':check()
