"""Tiny end-to-end ideal device run, including every serialized training circuit."""
from pathlib import Path
import numpy as np
from roots import Grid
import check,qasm,gain,engines
from device import Device

def run():
    x=np.array([[.2,.2],[.3,.3],[.8,.9],[.1,.3],[.4,.4],[.7,.7],[.9,.7],[.8,.8]])
    grid=Grid(2,1)
    for b,shots in [(3,16),(0,128)]:
        rng=np.random.default_rng(90031)
        def simulator(path,n):
            lines=path.read_text().splitlines()
            p,_=check.simulate(lines)
            codes=rng.multinomial(n,p/p.sum())
            return {format(i,'0%db'%(len(p).bit_length()-1)):int(k) for i,k in enumerate(codes) if k}
        dev=Device(simulator,phase_bits=b,shots=shots)
        pulses,p=dev.fit(grid,x,readout=1024)
        assert abs(p.sum()-1)<1e-14
        print('Phase bits, jobs, shots, fitted pulses, frequencies',b,len(dev.jobs),sum(j[-1] for j in dev.jobs),pulses,p)
    # Verify actual emitted Toffoli counts independently of the resource formula.
    for ns in ([3,1,0,2],[0,1],[1,1,1,1,0,0,0,0]):
        d=gain.Data(np.array(ns));gates=[(0,0,.21)];L=8
        e=engines.Engine('phase',rng,L);e.prepare(d);e(d,gates)
        n,seq,read=qasm.phase_circuit(d,gates,L)
        count=sum(tag=='ccx' for tag,theta,bits in seq)
        assert n==e.width+3 and count==e.ccx+(2*d.m+1)*(L-1)
        print('Emitted versus predicted Toffoli count',count,e.ccx+(2*d.m+1)*(L-1))
    try:Device(lambda path,n:{'0':n-1},phase_bits=0,shots=2).fit(grid,x)
    except ValueError:pass
    else:raise AssertionError('Incomplete shot log accepted')
if __name__=='__main__':run()
