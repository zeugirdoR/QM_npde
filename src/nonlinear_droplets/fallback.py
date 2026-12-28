"""Classical sampler for the given nonlinear readout at requested Hellinger tolerance.
If the uniform bound is small, it never allocates B^d entries. Otherwise it uses a dense FFT.
"""
import numpy as np
from math import log,sqrt
from roots import Grid
import filter
def prepare(bins,B,R,T=9,epsilon=.005):
    x=np.asarray(bins)
    if x.dtype.kind not in 'iu' or x.ndim!=2 or not x.size or B<2 or B&(B-1) or x.max()>=B or x.min()<0:raise ValueError('Integer rows and a power-of-two number of bins required.')
    if not 0<epsilon<1 or T is not None and T<1 or R<1 or R&(R-1):raise ValueError('Invalid parameters')
    z,n=np.unique(x,axis=0,return_counts=True);d=x.shape[1];L=B.bit_length()-1
    g=Grid(d,L);a=(np.sqrt(n/n.sum()).sum())**2; C=(R*R-1)/3.
    if C==0:return None,0.
    logp=log(a)-d*log(B)
    logs=log(C)+.5*(logp-log(2))
    if T is not None:logs=min(logs,.5*log(T)+log(C)+logp)
    if logs<=log(epsilon):return None,float(np.exp(logs))
    # A polynomial worst-case bound is not necessarily a convenient table size.
    if g.M>2**24:raise MemoryError('This implementation limits the dense fallback to 16,777,216 cells.')
    idx=z.astype(np.int64)@(1<<(L*np.arange(d)))
    counts=np.zeros(g.M);counts[idx]=n
    q=filter.law(filter.state(filter.spectrum(g,counts),R),T)
    return q,0.
def sample(bins,B,R,draws,T=9,epsilon=.005,seed=101):
    q,err=prepare(bins,B,R,T,epsilon);rng=np.random.default_rng(seed)
    d=np.shape(bins)[1]
    if q is None:return rng.integers(B,size=(draws,d)),err
    L=B.bit_length()-1
    x=rng.choice(len(q),draws,p=q)
    return (x[:,None]>>(L*np.arange(d)))&(B-1),err
def check():
    rng=np.random.default_rng(17002)
    for d,B,n in [(3,4,100),(32,4,4096),(64,8,4096)]:
        rows=rng.integers(B,size=(n,d));R=filter.scale(Grid(d,B.bit_length()-1),n)
        y,lim=sample(rows,B,R,256,9,1.e-5)
        assert y.shape==(256,d) and lim<1.e-5
        print('d',d,'B',B,'N',n,'R',R,'H upper (0 denotes dense simulation)',lim)
if __name__=='__main__':check()
