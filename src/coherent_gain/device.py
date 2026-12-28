"""Backend-neutral device adapter. External execution is never invoked on import."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from gain import train
import qasm

class Device:
    """submit(path, shots) should synchronously return every raw bitstring count.
    Circuits are streamed to a file to avoid constructing a huge QASM string.
    The phase code with b bits has 2**(b+1)-1 state preparations or inverses.
    """
    def __init__(self,submit,phase_bits=4,shots=1):
        if phase_bits!=0 and phase_bits<2:raise ValueError('Need at least two phase bits')
        if not isinstance(shots,int) or shots<1:raise ValueError('Need positive raw shot count')
        self.submit=submit
        self.bits=phase_bits
        self.shots=shots
        self.jobs=[]
    def execute(self,circuit,shots):
        n,seq,read=circuit
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'circuit.qasm'
            qasm.write(path,n,seq,read)
            counts=dict(self.submit(path,shots))
        self.jobs.append((n,len(read),shots))
        return counts
    def __call__(self,d,pulses):
        c=qasm.phase_circuit(d,pulses,1<<self.bits) if self.bits else qasm.score_circuit(d,pulses)
        return qasm.raw_mean(self.execute(c,self.shots),self.bits or 1,self.shots,bool(self.bits))
    def fit(self,g,X,readout=0):
        """Omit readout for a compact pulse-list answer, or get a final frequency table."""
        if not isinstance(readout,int) or readout<0:raise ValueError('Invalid readout count')
        pulses=train(g,X,self)
        if not readout:return pulses,None
        counts=self.execute(qasm.final_circuit(g.m,pulses),readout)
        freq=np.zeros(g.M)
        for word,k in counts.items():
            if len(word)!=g.m or set(word)-set('01') or type(k) is not int or k<0:
                raise ValueError('Malformed raw counts')
            freq[int(word,2)]+=k
        if sum(counts.values())!=readout:raise ValueError('Incomplete final readout')
        return pulses,freq/readout
