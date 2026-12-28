"""Independent exact check of the 104-wire serialized program.
Discard spent record qubits at the channel level, without any outcome selection."""
import numpy as np,device,json,re
from pathlib import Path
from functools import lru_cache
@lru_cache(None)
def blocks(segment,m,d):
    D=1<<m;R=1<<d;U=np.eye(D*R,dtype=complex);ids=np.arange(D*R)
    for op in segment:
        name,mask,t,a=device.parse(op)
        assert (mask|t)<D*R
        if name=='cx':
            marked=(ids&mask)==mask
            U[marked]=U[ids[marked]^t]
        elif name=='cu1':
            U[(ids&(mask|t))==(mask|t)]*=np.exp(1j*a)
        else:
            assert name in ('h','ry')
            if name=='ry':c=np.cos(a/2);s=np.sin(a/2);b=-s;e=c
            else:c=s=b=1/np.sqrt(2);e=-c
            v=U.reshape(-1,2,t,D*R)
            x=v[:,0].copy();y=v[:,1].copy()
            v[:,0]=c*x+b*y;v[:,1]=s*x+e*y
    assert np.max(abs(U.conj().T@U-np.eye(D*R)))<1e-11
    mats=U.reshape(R,D,R,D).transpose(2,0,1,3)
    return [[(j,t.copy()) for j,t in enumerate(row) if np.max(abs(t))>1e-13] for row in mats]
def simulate(text,m,d):
    D=1<<m;R=1<<d;n=m+d
    lines=text.splitlines()
    assert lines[-m:]==[f'measure q[{i}] -> c[{i}];' for i in range(m)]
    wires=int(re.match(r'qreg q\[(\d+)\];',lines[2])[1])
    rho=np.zeros((R,D,D),complex);rho[0,0,0]=1.
    steps=[];cur=[]
    for op in lines[4:-m]:
        name,mask,t,a=device.parse(op)
        if t>=(1<<n):
            assert name=='cx' and t==1<<(n+len(steps)) and 1<<m<=mask<1<<n
            steps.append((tuple(cur),mask>>m));cur=[]
        else:cur.append(op)
    assert len(steps)==wires-n==95
    steps.append((tuple(cur),None))
    for segment,bit in steps:
        y=np.zeros_like(rho)
        for i,row in enumerate(blocks(segment,m,d)):
            # Verify that the CNOT to a fresh record separates every pair of outgoing memory blocks.
            if bit is not None:assert len(row)==len({j&bit for j,T in row})
            for j,T in row:y[j]+=T@rho[i]@T.conj().T
        rho=y
    return np.diag(rho.sum(0)).real
if __name__=='__main__':
    q=simulate(Path('long96_dephased.qasm').read_text(),6,3)
    ref=json.loads(Path('long96.json').read_text())['programs']['dephased']['expected']
    err=np.max(abs(q-ref));print('104-wire dephased circuit, 95 discarded records, independent gate error',err,'mass',q.sum(),blocks.cache_info())
    assert err<1.e-10
