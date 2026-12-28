"""Sample or query the full two-pulse law from integer cell addresses without a dense grid in the sparse regime."""
from collections import Counter
from bisect import bisect_right
from math import sqrt,log
import random
import numpy as np
import pair
from roots import Grid

class Law:
    def __init__(self,g,ids,tau=.5,maxcells=2**22):
        if g.m<2 or tau<=0:raise ValueError('Use at least four cells and a positive threshold scale')
        counts=Counter(int(i) for i in ids)
        if not counts or min(counts)<0 or max(counts)>=g.M:raise ValueError('Invalid address')
        self.g=g
        self.seen=sorted(counts);S=len(counts);M=g.M;N=sum(counts.values())
        self.sparse=S<M and S/M<tau*tau*log(M)/N
        if self.sparse:
            self.offsets=[x-i for i,x in enumerate(self.seen)]
            q,self.meta=pair.sparse(g,np.array([counts[x] for x in self.seen]),tau)
            self.mass=dict(zip(self.seen,q[:-1]))
            self.other=q[-1]
            weights=q.copy();weights[-1]*=float(M-S)
        else:
            if M>maxcells:raise MemoryError('This example caps the dense branch. Raise maxcells with sufficient memory.')
            n=np.zeros(M,int);n[self.seen]=[counts[x] for x in self.seen]
            self.mass,self.meta=pair.fit_n(g,n,tau)
            weights=self.mass
        self.cdf=np.cumsum(weights);self.cdf/=self.cdf[-1]
    def probability(self,addr):
        if not 0<=addr<self.g.M:raise ValueError('Invalid address')
        if self.sparse:return self.mass.get(addr,self.other)
        return self.mass[addr]
    def sample(self,draws,seed=715):
        rng=random.Random(seed);ans=[]
        for _ in range(draws):
            j=bisect_right(self.cdf,rng.random())
            if not self.sparse:x=j
            elif j<len(self.seen):x=self.seen[j]
            else:
                t=rng.randrange(self.g.M-len(self.seen))
                x=t+bisect_right(self.offsets,t)
            ans.append(x)
        return ans
def check():
    rng=random.Random(531)
    for m in (4,5,7,8):
        g=Grid(m,1)
        for N in (2,3,8,21):
            rows=[rng.randrange(g.M) for _ in range(N)]
            law=Law(g,rows)
            q,_=pair.fit_n(g,np.bincount(rows,minlength=g.M))
            assert max(abs(q[i]-law.probability(i)) for i in range(g.M))<1.e-12
            if law.sparse:
                assert [i+bisect_right(law.offsets,i) for i in range(g.M-len(law.seen))]==sorted(set(range(g.M))-set(rows))
    for d in (16,32,64):
        g=Grid(d,2)
        inputs=[rng.randrange(g.M) for _ in range(4096)]
        law=Law(g,inputs)
        assert law.sparse
        a=law.sample(65536)
        print('d',d,'M',g.M,'S',len(law.seen),'new addresses',sum(x not in law.mass for x in a),'of',len(a))
if __name__=='__main__':check()
