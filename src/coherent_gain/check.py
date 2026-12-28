"""Independent elementary-gate replay of the serialized QASM. No network or SDK."""
from math import pi,sqrt,sin,cos
import re
from pathlib import Path
import numpy as np
import gain, engines, qasm
from roots import target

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
    counts=np.array([3,1,0,2],int)
    d=gain.Data(counts)
    old=[(0,0,.14),(1,1,-.19)]
    proposal=(0,0,-.11)
    for theta in [-.11,.11]:
        new=gain.ordered(old+[(0,0,theta)])
        w=gain.ordered(old+[(0,0,pi/2+theta/2)])
        A=engines.state(2,old);B=engines.state(2,new)
        exact=gain.gamma_ratio(counts+.5)@(B-A)/gain.gamma_ratio(d.A)
        m=engines.mean(d,w)
        ns,spec,read=qasm.score_circuit(d,w)
        lines=list(qasm.emit(ns,spec,read))
        sign,vec=simulate(lines)
        mu=sign[0]-sign[1]
        estimated=d.scale*2*sin(theta/2)*mu
        assert abs(m-mu)<1e-12 and abs(estimated-exact)<1e-12
        print('Theta, directly integrated posterior gain, gate gain, flag mean',theta,exact,estimated,mu)
        if theta<0:
            Path('gain_test.qasm').write_text('\n'.join(lines)+'\n')
            qasm.write('gain_phase.qasm',*qasm.phase_circuit(d,w,16))
            phase,_=simulate(Path('gain_phase.qasm').read_text().splitlines())
            print('QPE16 gate-law max discrepancy',max(abs(phase-gain.distribution(m,16))))
            print('QPE16 decoded gain',phase@gain.decode(np.arange(16),16)*2*sin(theta/2)*d.scale)
            assert max(abs(phase-gain.distribution(m,16)))<1.e-11
    # Check arbitrary pulse positions, including both signs, in noncommuting circuits.
    rng=np.random.default_rng(99231);errors=[]
    for _ in range(300):
        m=int(rng.integers(2,11))
        d=gain.Data(rng.integers(0,26,1<<m))
        gates=gain.ordered([(j,int(rng.integers(1<<j)),float(rng.uniform(-.2,.2))) for j in range(m)])
        j=int(rng.integers(0,m));s=int(rng.integers(1<<j));theta=float(rng.uniform(-.3,.3))
        x=engines.state(m,gates)
        y=engines.state(m,gain.ordered(gates+[(j,s,theta)]))
        z=gain.ordered(gates+[(j,s,pi/2+theta/2)])
        assert min(x.min(),y.min())>0
        ref=float(gain.gamma_ratio(d.counts+.5)@(y-x)/gain.gamma_ratio(d.A))
        errors.append(abs(ref-2*sin(theta/2)*d.scale*engines.mean(d,z)))
    print('Largest absolute gain error in 300 random tests',max(errors))
    assert max(errors)<1e-12
    for L in (4,8,16,128,1024):
        vals=gain.decode(np.arange(L),L)
        errs=[]
        for mu in np.linspace(-1.,1.,501):
            p=gain.distribution(mu,L)
            errs.append(abs(float(p@vals)-mu))
            assert p@((vals-mu)**2)<=gain.sign_std(L)**2+1e-13
        print('L, max mean error, SD bound',L,max(errs),gain.sign_std(L))
        assert max(errs)<1e-12
    assert qasm.raw_mean({'0':13,'1':7},1,20)==.3
    try:qasm.raw_mean({'0':1},1,2)
    except ValueError:pass
    else:raise AssertionError('A shot was dropped')
if __name__=='__main__':run()
