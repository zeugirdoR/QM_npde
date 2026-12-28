#!/usr/bin/env python3
"""Numerical checks of local collision masks and their measured contrast.
Run with python3 droplet_collisions.py. Requires only NumPy.
Dense states are validation references for small systems. The physical circuit
and the efficient classical formulas do not construct those arrays.
"""
import numpy as np

def overlap(d):
    """R^3 times the contact integral, d in units of R, angular integral analytic."""
    if d >= 2:
        return 0.
    C = 105/(32*np.pi)
    t, w = np.polynomial.legendre.leggauss(48)
    if d == 0:
        x = (t+1)/2
        return 4*np.pi*C**2*np.sum(w*x*x*(1-x*x)**4)/2
    edges = sorted(set([0., 1., abs(1.-d)]))
    total = 0.
    for lo,hi in zip(edges[:-1],edges[1:]):
        x = lo+(hi-lo)*(t+1)/2
        power = lambda v: np.maximum(0.,1-v*v)**3
        total += (hi-lo)/2*np.sum(w*x*(1-x*x)**2*(power(x-d)-power(x+d)))
    return C**2*np.pi*total/(3*d)

def had(x):
    """H tensor power on the last axis, normalized."""
    y=np.array(x,dtype=complex,copy=True,order='C')
    M=y.shape[-1]
    assert M>0 and M&(M-1)==0
    d=1
    while d<M:
        u=y.reshape(-1,2,d)
        v=u[:,0].copy()
        u[:,0]=v+u[:,1]
        u[:,1]=v-u[:,1]
        d*=2
    return y/np.sqrt(M)

def bits(x,m):
    return (np.asarray(x,dtype=np.int64)[...,None]>>np.arange(m))&1

def pm(s):
    return 1-2*(s%2)

def bridge_sign(m):
    """Pair consecutive data bits a_i, b_i."""
    v=bits(np.arange(2**m),m)
    return pm(np.sum(v[:,::2]*v[:,1::2],axis=-1))

def direct(F,G):
    """Normalized overlap and total probability, all readout bits retained."""
    d=bridge_sign(F.shape[-1].bit_length()-1)
    hF=had(F)/np.sqrt(F.shape[-1])
    hG=had(G)/np.sqrt(G.shape[-1])
    # First axis of law conditional on the arm outcome, before summing over data.
    plus=abs(hF+hG)**2/4
    minus=abs(hF-hG)**2/4
    return ((plus-minus)*d).sum(axis=-1),(plus+minus).sum(axis=-1)

def check_matched():
    err=0.
    n=0
    for r in range(1,6):
        m=2*r
        x=bits(np.arange(1<<m),m)
        a,b=x[:,::2],x[:,1::2]
        q=lambda v: (v[:,:-1]*v[:,1:]).sum(axis=1)
        L=np.eye(r,k=1,dtype=int)+np.eye(r,k=-1,dtype=int)
        for start in range(0,1<<m,64):
            ctx=bits(np.arange(start,min(1<<m,start+64)),m)
            u,z=ctx[:,:r],ctx[:,r:]
            F=pm(q(a)[None,:]+u@a.T+z@b.T)
            G=F*pm((z@L)@a.T)
            obs,norm=direct(F,G)
            expected=pm(q(z)+(u*z).sum(axis=1))
            err=max(err,abs(norm-1).max(),abs(obs-expected).max())
            n+=len(ctx)
    print('Matched chain, contexts checked, maximum error:',n,err)
    assert n==1364 and err<1e-12

def check_nine_atoms():
    """Direct 9-qubit state, including four pinned inputs.
    All 15 physical two-body phases are applied. Each CNOT is H CZ H.
    """
    ids=np.arange(512)
    X=bits(ids,9)
    a0,b0,a1,b1,c,u0,u1,z0,z1=range(9)
    def run(u,z,theta):
        psi=np.zeros(512,complex)
        psi[(ids>>5)==(u+4*z)]=1/np.sqrt(32)
        def phase(i,j,phi):
            psi[:]*=np.exp(1j*phi*X[:,i]*X[:,j])
        def H(i):
            psi[:]=(pm(X[:,i])*psi+psi[ids^(1<<i)])/np.sqrt(2)
        def cx(i,j):
            H(j); phase(i,j,np.pi); H(j)
        def ccz(i,j,k):
            phase(i,j,np.pi/2); phase(i,k,np.pi/2)
            cx(j,k); phase(i,k,-np.pi/2); cx(j,k)
        phase(a0,a1,-theta)
        for i,j in [(a0,u0),(a1,u1),(b0,z0),(b1,z1)]:
            phase(i,j,np.pi)
        ccz(c,a0,z1); ccz(c,a1,z0)
        for i in range(5):
            H(i)
        probs=abs(psi)**2
        score=pm(X[:,c]+X[:,a0]*X[:,b0]+X[:,a1]*X[:,b1])
        return probs[score>0].sum(),probs.sum()
    err=0.
    for u in range(4):
        for z in range(4):
            p,norm=run(u,z,np.pi)
            target=(1+pm((z==3)+(u&z).bit_count()))/2
            err=max(err,abs(p-target),abs(norm-1))
    for theta in np.linspace(0,2*np.pi,65):
        p,norm=run(0,3,theta)
        err=max(err,abs(p-(1+np.cos(theta))/4),abs(norm-1))
    print('Nine atoms, 16 contexts and 65-point fringe, maximum error',err)
    print('Nominal plus probabilities for u=00, z=00,01,10,11:',
          np.round([run(0,z,np.pi)[0] for z in range(4)],9))
    print('Fringe for u=00,z=11 at 0, pi/2, pi, 3pi/2, 2pi:',
          np.round([run(0,3,t)[0] for t in np.linspace(0,2*np.pi,5)],9))
    assert err<1e-12

def chain_masks(params,r):
    """Within-cell phases on a,b,ab and an a_i a_(i+1) phase between cells."""
    x=bits(np.arange(4**r),2*r)
    a,b=x[:,::2],x[:,1::2]
    return np.exp(1j*(a@params[:,0]+b@params[:,1]+(a*b)@params[:,2]
                      +(a[:,:-1]*a[:,1:])@params[:-1,3]))

def transfer(f,g):
    """Exact 16-state classical contraction for a chain of arbitrary pulses."""
    x=bits(np.arange(16),4)
    a,b,c,d=x.T
    sign=pm((a^c)*(b^d))
    local=np.stack([a,b,a*b])
    other=np.stack([c,d,c*d])
    left=np.outer(a,a)
    right=np.outer(c,c)
    for j in range(len(f)):
        v=sign*np.exp(1j*(f[j,:3]@local-g[j,:3]@other))/8
        if j==0:
            state=v
        else:
            state=(state@np.exp(1j*(f[j-1,3]*left-g[j-1,3]*right)))*v
    return state.sum().real

def check_continuous():
    rng=np.random.default_rng(10532)
    err=0.
    for r in range(1,7):
        for _ in range(30):
            f,g=rng.uniform(-np.pi,np.pi,(2,r,4))
            s,norm=direct(chain_masks(f,r),chain_masks(g,r))
            err=max(err,abs(norm-1),abs(s-transfer(f,g)))
    print('Continuous phases, 180 trials, 16-state vs wavefunction error:',err)
    assert err<1e-12

def disjoint():
    err=0.
    for r in range(1,7):
        for phi in (0.,.37,1.,np.pi/2,np.pi):
            params=np.zeros((r,4)); params[:,2]=phi
            F=chain_masks(params,r)
            s,norm=direct(F,F)
            err=max(err,abs(s-((3+np.cos(phi))/4)**r),abs(norm-1))
    assert err<1e-12
    print('Independent pairs, maximum error:',err)
    print('m   s(pi)     kappa(pi)    1/kappa   kappa(1/sqrt(m))')
    for m in (2,4,8,16,32,64):
        print('%2d  %.5g    %.5g    %d   %.6f'%(
            m,2.**(-m/2),2.**(-m),2**m,((3+np.cos(1/np.sqrt(m)))/4)**m))

def fit_demo():
    """Use the exact parity score as a classical counterpart to the ideal hardware."""
    rng=np.random.default_rng(9783)
    print('Fit: N, bins, mean integrated absolute error, standard error')
    for N,J in ((512,16),(4096,32),(32768,64)):
        err=[]
        grid=(np.arange(J*128)+.5)/(J*128)
        target=(2*grid*(1-grid)).reshape(J,128)
        for _ in range(120):
            c=rng.integers(16,size=N)
            u,z=c%4,c//4
            s=pm((z==3).astype(int)+(z&u)%2+((z&u)>>1))
            t=rng.random(N)
            b=np.where(2*rng.random(N)-1<s*2*t*(1-t),1,-1)
            r=J*np.bincount((t*J).astype(int),weights=b*s,minlength=J)/N
            h=np.clip((9*np.roll(r,1)+16*r+9*np.roll(r,-1))/34,-.5,.5)
            err.append(abs(h[:,None]-target).mean())
        print('%5d  %2d    %.6f    %.6f'%(N,J,np.mean(err),np.std(err,ddof=1)/np.sqrt(len(err))))

if __name__=='__main__':
    assert abs(overlap(0)-35/(22*np.pi))<1e-13
    print('Coincident R^3 I(0):',overlap(0))
    print('I(d)/I(0) at d/R=0, 0.5, 1, 1.5, 2:',
          np.round([overlap(d)/overlap(0) for d in np.arange(5)/2],9))
    check_matched()
    check_nine_atoms()
    check_continuous()
    disjoint()
    fit_demo()
