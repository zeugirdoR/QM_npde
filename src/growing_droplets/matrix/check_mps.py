"""Independent logical-register evolution versus in-flight MPS truncation."""
import os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[var]='1'
import numpy as np
from mps import simulate, evolve, amplitudes, sample

def path(m,R):
    period=2*(m-1)
    return [min(j%period,period-j%period) for j in range(R*period+1)]
def orthogonal(rng):
    G,_=np.linalg.qr(rng.normal(size=(4,4)))
    if np.linalg.det(G)<0:G[:,0]*=-1
    return G

def direct(seq,m):
    M=1<<m
    a=np.zeros((M,2));a[:,0]=1/np.sqrt(M)
    ids=np.arange(M)
    for j,G in seq:
        lo=ids[(ids>>j)&1==0]
        hi=lo+(1<<j)
        t=np.concatenate((a[lo],a[hi]),axis=1)@G.T
        a[lo]=t[:,:2];a[hi]=t[:,2:]
    return a

def test():
    rng=np.random.default_rng(240632)
    errors=[];amp=[];probs=[];gaps=[];bounds=[];rank=[]
    for m in [2,3,4,6,8,10,12]:
        for R in [1,2,4,6]:
            seq=[(j,orthogonal(rng)) for j in path(m,R)]
            a=direct(seq,m);p=np.sum(a**2,axis=1)
            cores,diag=evolve(seq,m,None)
            amp.append(abs(amplitudes(cores)-a).max())
            rank.append(diag['peak_bond'])
            assert diag['peak_bond']<=min(4**R,2**((m+1)//2))
            for cap in (1,2,4,8,16,32,64,None):
                q,info=simulate(seq,m,cap)
                if cap is None:errors.append(max(abs(p-q)))
                tv=np.abs(p-q).sum()/2
                assert tv <= info['error_bound']+1.e-11
                if cap is not None:assert info['peak_bond']<=cap
                gaps.append(tv);bounds.append(info['error_bound'])
                sites,_=evolve(seq,m,cap)
                for _ in range(5):
                    x,pr=sample(sites,rng)
                    probs.append(abs(pr-q[x]))
                if m<=4:
                    for w in range(1<<m):
                        _,pr=sample(sites,rng,w)
                        probs.append(abs(pr-q[w]))
            if m==12:print('Random 12-bit signal, traversals back and forth',R,'peak exact bond',rank[-1])
    print('Comparisons',len(gaps),'max exact probability and amplitude error',max(errors),max(amp))
    print('Conditional draw checks',len(probs),'max absolute error',max(probs))
    print('All trace distance upper bounds passed, largest observed TV',max(gaps))
    assert max(errors+amp+probs)<1.e-11
if __name__=='__main__':test()
