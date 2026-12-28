"""Independent elementary-gate replay of the serialized QASM. No network or SDK."""
from math import pi,sqrt,sin,cos
import re
from pathlib import Path
import numpy as np
import circuit, transient as tr, driver
from roots import Grid

def parse(lines):
    n=int(re.findall(r'\d+',lines[2])[0]);gates=[];regs=[]
    for entry in lines[4:]:
        q=tuple(map(int,re.findall(r'q\[(\d+)\]',entry)))
        if entry.startswith('measure'):
            regs.append(q[0]);continue
        tag=entry.split()[0]
        u=None
        if '(' in tag:
            tag,v=tag.split('(')
            u=float(v[:-1])
        gates.append((tag,u,q))
    return n,gates,regs

def simulate(lines):
    n,seq,read=parse(lines)
    idx=np.arange(1<<n)
    vec=np.zeros(len(idx),complex);vec[0]=1
    arrays={}
    for tag,u,w in seq:
        if (tag,w) not in arrays:
            bits=[(idx>>i)&1 for i in w]
            if tag in ('x','cx','ccx','ry','h'):
                ii=idx[(bits[-1]==0)&np.all(np.stack(bits[:-1]+[np.ones_like(idx)]),axis=0)]
                jj=ii+(1<<w[-1])
            elif tag in ('cz','cu1'):
                ii=idx[bits[0]*bits[1]==1];jj=None
            elif tag=='swap':
                ii=idx[(bits[0]==0)&(bits[1]==1)]
                jj=ii+(1<<w[0])-(1<<w[1])
            else:raise ValueError(tag)
            arrays[tag,w]=(ii,jj)
        i,j=arrays[tag,w]
        if tag=='ry':
            c=cos(u/2);s=sin(u/2)
            vec[i],vec[j]=c*vec[i]-s*vec[j],s*vec[i]+c*vec[j]
        elif tag=='h':
            vec[i],vec[j]=(vec[i]+vec[j])/sqrt(2.),(vec[i]-vec[j])/sqrt(2.)
        elif tag in ('cz','cu1'):vec[i]*=-1 if tag=='cz' else np.exp(1j*u)
        else:vec[i],vec[j]=vec[j],vec[i]
    assert abs(np.linalg.norm(vec)-1)<1e-10
    label=sum(((idx>>q)&1)<<j for j,q in enumerate(read))
    return np.bincount(label,weights=abs(vec)**2,minlength=1<<len(read)),vec

def run():
    from scipy.linalg import expm
    from collections import Counter
    rng=np.random.default_rng(38293);largest=0
    for m in (2,3,4,5,6):
        g=Grid(1,m);e=tr.uniform(g)
        for basis in tr.BASES:
            sp=tr.spectrum(g,rng.integers(0,110,g.M),basis)
            seq=tr.pulses(sp,0.)
            payload=circuit.angles(g,seq)
            program=list(circuit.qasm(g,payload))
            state=tr.propagate(g,seq); direct=tr.direct_amp(sp,0.)
            p,v=simulate(program)
            largest=max(largest,max(abs(v[:g.M]-state)),np.linalg.norm(v[g.M:]),max(abs(state-direct)))
            assert np.max(abs(p-direct**2))<1.e-10
            gates=Counter(t for t,_,_ in circuit.gates(g,payload))
            assert all(gates[k]==n for k,n in circuit.resources(g,len(seq)).items() if k!='width')
    print('Largest signed amplitude or scratch error',largest)
    assert largest<1.e-10
    g=Grid(2,2)
    n=np.array([2,3,1,7,5,10,65,110,1,6,4,11,3,29,172,16])
    sp=tr.spectrum(g,n,'cosine');stop=.95
    seq=tr.pulses(sp,stop);e=tr.uniform(g)
    z=e.copy();Q=[]
    for theta,w,_ in seq:
        A=np.outer(w,e)-np.outer(e,w);Q.append(A)
        z=expm(A*theta)@z
    assert len(seq)>1
    print('Example pulse labels and angles',[(s,a) for a,w,s in seq])
    print('Commutator Frobenius norm',np.linalg.norm(Q[0]@Q[1]-Q[1]@Q[0]))
    assert abs(np.linalg.norm(Q[0]@Q[1]-Q[1]@Q[0])-sqrt(2))<1.e-10
    print('Reversal TV',.5*np.abs(z**2-tr.propagate(g,seq,'reverse')**2).sum())
    ref=tr.direct_amp(sp,stop)
    gate=list(circuit.qasm(g,circuit.angles(g,seq)))
    Path('finite_time.qasm').write_text('\n'.join(gate)+'\n')
    p,v=simulate(Path('finite_time.qasm').read_text().splitlines())
    print('Matrix vs shortcut and emitted gates vs matrix',np.max(abs(z-ref)),np.max(abs(v[:16]-z)))
    assert max(abs(p-ref**2))<1.e-12 and np.linalg.norm(z-ref)<1.e-12
    # Submit every training circuit in a small, seeded device replay.
    def sim(lines,S):
        p,_=simulate(list(lines));b=rng.multinomial(S,p/p.sum())
        return {format(i,'04b'):int(x) for i,x in enumerate(b) if x}
    ids=np.repeat(np.arange(16),n)
    X=((ids[:,None]>>np.array([0,2]))%4+.5)/4
    y,log=driver.run(g,rng.permutation(X),driver.Device(sim),1024)
    print('Tiny adaptive fit via every serialized gate',log,'sum',y.sum())
    assert y.sum()==1
    for batch in (np.zeros(16,dtype=int),np.ones(16),np.array([-1]+[1]*15)):
        try:driver.valid(g,batch,16)
        except ValueError:pass
        else:raise AssertionError()
if __name__=='__main__':run()
