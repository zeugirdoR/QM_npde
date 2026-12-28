"""Independent elementary-gate replay of the serialized QASM. No network or SDK."""
from math import pi,sqrt,sin,cos
import re
from pathlib import Path
import numpy as np
import quantum as q, bath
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

from itertools import product
from scipy.stats import poisson
def reduced(v,M):
    u=v.reshape(-1,M)
    return u.T@u.conj()
def fixed(c,L,r):
    rho=np.zeros((len(c),len(c)),complex)
    for record in product(range(len(c)),repeat=L):
        passed=np.bincount(record,minlength=len(c))>=r
        passed[0]=True
        v=c*passed
        rho+=np.prod(abs(c[list(record)])**2)*(np.outer(v,v.conj())+np.diag(~passed*abs(c)**2))
    return rho
def run():
    g=Grid(2,1);n=np.array([70,5,2,1])
    c=bath.F(g,'walsh',bath.pilot(n))
    W=np.stack([bath.F(g,'walsh',e) for e in np.eye(g.M)])
    for L,r in [(2,1),(4,4)]:
        width,gates,m=q.fixed_bath(n,L,r)
        lines=list(q.export(width,gates,m))
        Path(f'copies_{L}_threshold_{r}.qasm').write_text('\n'.join(lines)+'\n')
        p,v=simulate(lines)
        rho=reduced(v,g.M);ref=W@fixed(c,L,r)@W.T
        ev=np.linalg.eigvalsh(rho);ev=ev[ev>1e-14]
        entropy=-ev@np.log2(ev)
        err=np.max(np.abs(rho-ref))
        print('Fixed L,r, width, gates',L,r,width,len(gates),'S(bits)',entropy,'max rho error',err,'all-shot probabilities',p)
        assert err<2.e-12 and entropy>0 and abs(p.sum()-1)<1e-10
    # Independent treatment of random memory size including zero copies.
    L0=2.7;r=2
    rho=sum(poisson.pmf(L,L0)*fixed(c,L,r) for L in range(9))
    # Total probability omitted after L=8 bounds trace-norm truncation error.
    s=bath.survival(abs(c)**2,L0,r);d=abs(c)**2*(1-s*s)
    exact=np.outer(s*c,(s*c).conj())+np.diag(d)
    print('Finite random-size sum max error, probability tail',np.max(abs(rho-exact)),poisson.sf(8,L0))
    assert np.max(abs(rho-exact))<poisson.sf(8,L0)
    # A second full independent check uses the Poisson law of per-mode occupancies.
    weights=np.array([0.,0.,0.,0.]);mixed=np.zeros((4,4))
    for mask in product((0,1),repeat=3):
        ok=np.array([1]+list(mask),bool)
        prob=np.prod(np.where(ok,s,1-s))
        mixed+=prob*(np.outer(c*ok,c*ok)+np.diag(abs(c)**2*(~ok)))
    assert np.max(abs(mixed-exact))<1.e-13
    rng=np.random.default_rng(3901);errs=[]
    for g in (Grid(2,1),Grid(2,2),Grid(2,3),Grid(1,4)):
        for basis in bath.BASES:
            for r in (1,4):
                n=rng.integers(1,20,g.M)
                key=(basis,1.1)
                width,seq,m=q.compressed(g,n,key,r)
                lines=list(q.export(width,seq,m))
                p,v=simulate(lines)
                ref,info=bath.predict(g,n,key,r=r,meta=True)
                errs.extend((float(np.max(abs(p-ref))),abs(np.sum(abs(reduced(v,g.M))**2)-info['purity'])))
                if basis=='fourier' and g==Grid(2,2) and r==4:
                    Path('compact_4x4.qasm').write_text('\n'.join(lines)+'\n')
                    print('Compressed Fourier counts, logical width, gate count',n,width,len(seq))
    print('Maximum compressed marginal or purity error over 32 circuits',max(errs))
    assert max(errs)<2.e-10
if __name__=='__main__':run()
