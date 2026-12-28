"""Paired exact-score study on old and fresh inputs. Truth is used only in evaluation."""
import numpy as np
from math import sqrt,pi
from scipy.stats import qmc
from scipy.special import betaln
from roots import Grid
import tasks
CASES=tasks.SUITE+[('blocks',3,4),('bend',4,3)]
SIZES=(4096,65536)
BLOCKS=np.random.default_rng(751730).gamma(.55,size=64)
BLOCKS/=BLOCKS.sum()

def params(first,prev):
    mu=.5+.31*np.sin(3*pi*prev-.4)
    sharp=8+15*first
    return mu*sharp,(1-mu)*sharp

def data(law,g,N,seed):
    rng=np.random.default_rng(seed)
    if law=='blocks':
        z=rng.choice(64,N,p=BLOCKS)
        block=(z[:,None]>>(np.arange(3)*2))&3
        return (block+rng.random((N,3)))/4
    if law=='bend':
        X=np.empty((N,4));X[:,0]=rng.random(N)
        for j in range(1,4):X[:,j]=rng.beta(*params(X[:,0],X[:,j-1]))
        return X
    return tasks.draw(law,g,N,rng)

def continuous_weights(law,g):
    if law=='blocks':
        z=np.arange(g.M)
        parent=sum((((z>>(4*j))&15)//4)<<(2*j) for j in range(3))
        return np.tile(np.sqrt(BLOCKS[parent]/64.),(8,1))
    if law=='joint':
        # Exact up to negligible Fourier tail. Test convergence at a second resolution.
        def integrate(K):
            k=np.arange(1,1+K)
            a=np.fft.rfft(np.sqrt(1+.85*np.cos(2*pi*np.arange(2048)/2048))).real/2048
            cells=np.arange(g.M)[:,None]
            centers=(((cells>>(np.arange(g.d)*g.bits))&(g.B-1))+.5)/g.B
            z=centers[:,-1]-centers[:,:-1].sum(1)
            return (a[0]+2*np.cos(2*pi*z[:,None]*k)@(a[k]*np.sinc(k/g.B)**g.d))/sqrt(g.M)
        a=integrate(64)
        assert np.max(abs(a-integrate(128)))<1.e-13
        return np.tile(a,(8,1))
    if law!='bend':return tasks.quadrature(law,g,8,19)
    ans=[]
    for i in range(8):
        X=qmc.Sobol(4,scramble=True,seed=17842+i).random_base2(19)
        logp=np.zeros(len(X))
        for j in range(1,4):
            a,b=params(X[:,0],X[:,j-1])
            logp+=(a-1)*np.log(X[:,j])+(b-1)*np.log1p(-X[:,j])-betaln(a,b)
        ans.append(np.bincount(g.labels(X),weights=np.exp(.5*logp),minlength=g.M)*sqrt(g.M)/len(X))
    return np.stack(ans)

def assess(p,weights):
    assert np.isfinite(p).all() and p.min()>=0 and abs(p.sum()-1)<2.e-10
    a=weights@np.sqrt(p)
    H=np.sqrt(max(0.,1.-a.mean()))
    return dict(H=float(H),quad_se=float(a.std(ddof=1)/(2*sqrt(len(a))*H)))

