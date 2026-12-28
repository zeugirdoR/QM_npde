"""Raw-count controller. No availability of a device amplitude vector is assumed."""
import numpy as np
import circuit
import transient as tr
from roots import validation_loss

def valid(g,batch,shots):
    batch=np.asarray(batch)
    if (shots<1 or batch.shape!=(g.M,) or not np.issubdtype(batch.dtype,np.integer)
        or np.any(batch<0) or batch.sum()!=shots):
        raise ValueError('Expected a complete raw histogram with every shot')
    return batch

class Ideal:
    """Exact plane rotations and raw multinomial samples on the CPU."""
    def __init__(self,rng):self.rng=rng;self.tape=[];self.amplitudes=None
    def __call__(self,g,seq,payload,shots):
        v=tr.propagate(g,seq)
        p=v*v
        assert abs(p.sum()-1)<1.e-10
        batch=self.rng.multinomial(shots,p/p.sum())
        self.tape.append(batch);self.amplitudes=v
        return batch

class Replay:
    def __init__(self,tape):self.tape=iter(tape)
    def __call__(self,g,seq,payload,shots):return next(self.tape)

class Device:
    """submit receives an iterator over OpenQASM 2 lines and an integer shot count.
    Return raw counts keyed by fixed-width big-endian result strings.
    """
    def __init__(self,submit):self.submit=submit
    def __call__(self,g,seq,payload,shots):
        counts=self.submit(circuit.qasm(g,payload),shots)
        h=np.zeros(g.M,dtype=np.int64)
        for w,n in counts.items():
            if type(n) is not int or n<0 or len(w)!=g.m or set(w)-set('01'):
                raise ValueError('Malformed shot log')
            h[int(w,2)]+=n
        return valid(g,h,shots)

def run(g,X,backend,S=65536):
    """Estimate loss from unfiltered outputs at each distinct stopping point.
    Share the calibrated prefix angle arrays. The uniform risk is known exactly.
    """
    trn,va,n=g.split(X)
    best=(validation_loss(np.full(g.M,1/g.M),va),('uniform',100.))
    jobs=[];angle_pulses=0
    for k,basis in enumerate(tr.BASES):
        sp=tr.spectrum(g,trn,basis)
        seq=tr.pulses(sp,0. if k==0 else min(tr.STOPS))
        payload=circuit.angles(g,seq);angle_pulses+=len(seq)
        last=0
        for stop in tr.STOPS+((0.,) if k==0 else ()):
            L=sum(tag>=stop for theta,v,tag in seq)
            if L==last:continue
            last=L
            batch=valid(g,backend(g,seq[:L],payload[:L],S),S)
            jobs.append(L)
            # A half count per cell stabilizes validation only. Final table is raw.
            score=validation_loss((batch+.5)/(S+g.M*.5),va)
            if score<best[0]:best=(score,(basis,stop))
    key=best[1]
    seq=tr.schedule(g,n,key)
    payload=circuit.angles(g,seq);angle_pulses+=len(seq)
    batch=valid(g,backend(g,seq,payload,S),S)
    jobs.append(len(seq))
    return batch/S,dict(rule=key,jobs=jobs,shots=S*len(jobs),pulse_executions=S*sum(jobs),
                        compiled_pulses=angle_pulses,compiled_ry=2*(g.M-1)*angle_pulses)
