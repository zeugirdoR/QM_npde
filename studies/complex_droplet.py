#!/usr/bin/env python3
"""Reproduce the complex Droplet estimator, circuit checks, and Monte Carlo tests.

Only NumPy is required. No QRAM, device, or exponentially large data file is used.
The precision experiment simulates ordinary bin-by-bin amplitude estimation and
NOT the multidimensional query algorithm used for the best analytical bound.
"""
from itertools import product
import numpy as np

V = np.array([-1, 0, 1])
OFFSETS = np.arange(-3,4)
Z = (-3+1j*np.sqrt(55))/8
COIN = (4*np.eye(3)+3*Z*(1-np.eye(3)))/np.sqrt(34)
EXACT = np.array([2304,2466,6921,15922,6921,2466,2304])/34**3


def paths(signs=(1,1,1)):
    """Coherent endpoint amplitudes and classical path intensities."""
    amp=np.zeros((7,3),complex)
    incoherent=np.zeros((7,3))
    for jumps in product(range(3),repeat=3):
        u=1; weight=1.
        for v,sgn in zip(jumps,signs):
            weight*=COIN[v,u] if sgn>0 else COIN[v,u].conjugate()
            u=v
        row=sum(jumps)
        amp[row,u]+=weight
        incoherent[row,u]+=abs(weight)**2
    return amp,incoherent


def apply_walk(psi,signs=(1,1,1),inverse=False):
    """Last two registers are a periodic position and a three-state direction."""
    for s in (signs[::-1] if inverse else signs):
        C=COIN if s>0 else COIN.conj()
        if inverse:
            psi=np.stack([np.roll(psi[...,j],-v,axis=-1) for j,v in enumerate(V)],axis=-1)
            psi=psi@C.conj()
        else:
            psi=psi@C.T
            psi=np.stack([np.roll(psi[...,j],v,axis=-1) for j,v in enumerate(V)],axis=-1)
    return psi


def smooth(masses,weights=EXACT):
    """Exact classical simulation, allowing leading batch dimensions."""
    return sum(w*np.roll(masses,k,axis=-1) for k,w in zip(OFFSETS,weights))


def lookup(psi,table):
    """Coherent binary XOR lookup. This simulated operation is its own inverse."""
    m=psi.shape[1]
    assert m&(m-1)==0 and np.max(table)<m
    return psi[np.arange(len(table))[:,None],np.arange(m)[None,:]^table[:,None],:]


def ae_pmf(p,M):
    """Ideal QFT amplitude-estimation readout law for an event of probability p."""
    theta=np.arcsin(np.sqrt(np.clip(p,0.,1.)))/np.pi
    y=np.arange(M)/M
    def peak(d):
        d=(d+.5)%1-.5
        return (np.sinc(M*d)/np.sinc(d))**2
    prob=.5*(peak(theta-y)+peak(-theta-y))
    return prob/prob.sum()


def gaussian_bound():
    """Check the analytic one-dimensional Gaussian affinity bound by quadrature."""
    from math import erf
    f0=np.sqrt(2/np.pi)
    bound=3*np.sqrt(3)/(2*np.pi)
    nodes,weights=np.polynomial.legendre.leggauss(320)
    grid=np.r_[nodes*9-9,nodes*9+9]
    w=np.tile(weights*9,2)
    phi=lambda x: np.exp(-x*x/2)/np.sqrt(2*np.pi)
    worst=0.
    for mu in [0,.2,1.,-1.4,3.]:
        for u in [.04,.4,1.,1.5,3.,6.]:
            t=abs(mu)/np.sqrt(2*u*(1+u))
            F=f0*np.exp(-t*t/2)+t*erf(t/np.sqrt(2))
            affinity_sq=4*u**1.5/(1+u)**2 * np.exp(-u*t*t)*F**2
            direct=np.sum(w*abs(grid)*np.sqrt(phi(grid)*phi((grid-mu)/np.sqrt(u))/np.sqrt(u)))**2
            assert affinity_sq<=bound+1e-13
            worst=max(worst,abs(direct-affinity_sq))
    assert worst<2e-11
    print('Gaussian bound constant %.12f, n=100 cap %.12g, quadrature max error %.3g' %
          (bound,bound**100,worst))


def verify():
    I=np.eye(3)
    np.testing.assert_allclose(COIN.conj().T@COIN,I,atol=1e-14)
    cycle=COIN[0,0]*COIN[1,1]/(COIN[0,1]*COIN[1,0])
    assert abs(cycle.imag)>1.
    amp,inc=paths()
    w=(abs(amp)**2).sum(axis=1)
    np.testing.assert_allclose(w,EXACT,atol=1e-14)
    np.testing.assert_allclose(inc.sum(axis=1)*34**3,[2304,4329,8217,9604,8217,4329,2304])
    print('Coin unitarity, max error',np.max(abs(COIN.conj().T@COIN-I)))
    print('Phase cross ratio',cycle)
    print('Kernel numerators, denominator 39304',np.rint(w*34**3).astype(int))
    print('Return to initial bin, coherent / last coin conjugated / dephased',
          w[3],(abs(paths((1,1,-1))[0][3])**2).sum(),inc[3].sum())
    # Address register is retained. Uniform amplitudes on the 16 addresses
    # represent four Hadamards, applied before the lookup.
    table=np.array([1,3,0,7,2,1,1,4,5,7,2,0,1,0,2,1])
    K=8
    base=np.zeros((len(table),K,3),complex)
    base[:,0,1]=1/np.sqrt(len(table))
    loaded=lookup(base,table)
    p=np.bincount(table,minlength=K)/len(table)
    worst=0.
    for signs in product((-1,1),repeat=3):
        psi=apply_walk(loaded,signs)
        out=(abs(psi)**2).sum(axis=(0,2))
        kernel=(abs(paths(signs)[0])**2).sum(axis=1)
        back=lookup(apply_walk(psi,signs,inverse=True),table)
        worst=max(worst,abs(out.sum()-1),np.max(abs(out-smooth(p,kernel))),np.max(abs(back-base)))
    assert worst<1e-13
    print('All eight sign sequences, circuit/convolution/inverse worst error',worst)
    # Independent phase-estimation check on the actual address-position-coin state.
    psi=apply_walk(loaded)
    M=32; err=0.
    for j in range(K):
        y=psi.copy()
        history=[]
        for _ in range(M):
            history.append(y.copy())
            y[:,j,:]*=-1
            y=2*np.vdot(psi,y)*psi-y
        fourier=np.fft.fft(np.stack(history),axis=0)/M
        pmf=(abs(fourier)**2).sum(axis=(1,2,3))
        err=max(err,np.max(abs(pmf-ae_pmf(smooth(p)[j],M))))
    print('Full-state inverse QFT vs analytic phase distribution error',err)
    assert err<1e-12
    # A nonperiodic alternative uses a reflected 2K extension followed by folding.
    ext=np.r_[p,p[::-1]]/2
    folded=smooth(ext)[:K]+smooth(ext)[K:][::-1]
    assert np.isclose(folded.sum(),1.) and folded.min()>=0


def true_bin_masses(K):
    """Integral of f(x)=1+0.45 cos(2 pi x)+0.25 sin(4 pi x), x in [0,1]."""
    x=np.linspace(0,1,K+1)
    F=x+.45*np.sin(2*np.pi*x)/(2*np.pi)+.25*(1-np.cos(4*np.pi*x))/(4*np.pi)
    return np.diff(F)


def stats():
    rng=np.random.default_rng(9712041)
    inc=paths()[1].sum(axis=1)
    print('Density benchmark: n, K, then mean L1 (standard error).')
    print('Order: raw histogram | dephased | coherent | ordinary biweight')
    bi=np.maximum(0,1-(OFFSETS/3.5)**2)**2
    bi/=bi.sum()
    for n in [512,4096,32768,262144]:
        K=4*round(n**(1/3))
        p=true_bin_masses(K)
        hist=rng.multinomial(n,p,size=300)/n
        # Approximate the integrated L1 error on 64 equal subcells per output bin.
        fine=true_bin_masses(K*64).reshape(K,64)
        def error(q):
            return sum(np.abs(q/64-fine[:,i]).sum(axis=1) for i in range(64))
        errors=[error(q) for q in (hist,smooth(hist,inc),smooth(hist),smooth(hist,bi))]
        print(n,K,*['%.6f (%.6f)'%(e.mean(),e.std(ddof=1)/np.sqrt(len(e))) for e in errors])
        assert np.max(abs(smooth(hist).sum(axis=1)-1))<1e-12


def readout():
    """Equal charged sampler calls; classical direct samples are smoothed exactly.

    The source is the categorical law p, with an ideal reversible implementation
    for the quantum algorithm. No bandwidth bias is included: target = smooth(p).
    We draw phase measurement labels from their exact probability law. Runtime of
    this simulation is not a quantum hardware timing.
    """
    rng=np.random.default_rng(20261220)
    K=16; repetitions=9; trials=500
    p=true_bin_masses(K)
    target=smooth(p)
    print('Readout: M, oracle calls, mean L1 classical, mean L1 separate-bin QAE, zero-vector fallbacks')
    for M in (32,128,512,2048,8192,32768):
        # One forward preparation and (M-1) Grover iterates, each using U and U†.
        calls=K*repetitions*(2*M-1)
        classical=smooth(rng.multinomial(calls,p,size=trials)/calls)
        quant=np.zeros((trials,K))
        for j,pj in enumerate(target):
            outcomes=rng.choice(M,size=(trials,repetitions),p=ae_pmf(pj,M))
            quant[:,j]=np.median(np.sin(np.pi*outcomes/M)**2,axis=1)
        zero=quant.sum(axis=1)<1e-14
        quant[zero]=1/K
        quant/=quant.sum(axis=1,keepdims=True)
        err=lambda x:np.abs(x-target).sum(axis=1).mean()
        print(M,calls,'%.8f'%err(classical),'%.8f'%err(quant),sum(zero))


if __name__=='__main__':
    gaussian_bound()
    verify()
    stats()
    readout()
