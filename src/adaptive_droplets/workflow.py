"""Two rounds of OpenQASM 2 with classical feed-forward. No transformed data scores needed."""
from dataclasses import dataclass
import math,numpy as np
import adaptive,chip

def summarize(rows,d):
    """Consume a stream of integer rows already quantized to four bins, exactly once."""
    if d<2:raise ValueError('choose d >= 2')
    A={};n=0
    for x in rows:
        if len(x)!=d or any(k<0 or k>3 or int(k)!=k for k in x):raise ValueError('four-bin rows required')
        pos=sum((int(x[j])&1)<<(j-1) for j in range(1,d))
        A[pos]=A.get(pos,0)+1j**(sum(map(int,x))%4);n+=1
    if n==0:raise ValueError('at least one observation is required')
    return n,{k:v for k,v in A.items() if v}
def counts_ok(raw,D,n):
    z=np.asarray(raw)
    if z.shape!=(D,) or not np.all(z==np.floor(z)) or (z<0).any() or z.sum()!=n:
        raise ValueError('expected every shot in the specified address order')
    return z.astype(np.int64)
@dataclass
class Fit:
    ids:np.ndarray
    z:np.ndarray
    def pdf(self,X):
        return adaptive.query(np.asarray(X),self.ids,self.z)
class Program:
    def __init__(self,n,A,d,tau=None):
        self.n=n;self.d=d;self.D=1<<(d-1);self.A=A
        self.S=self.D*adaptive.energy(A)/n**2
        self.tau=adaptive.threshold(n,self.D) if tau is None else tau
        if self.tau<=0:raise ValueError('tau must be positive')
        self.T,self.cut,self.R=adaptive.budget(self.S,self.tau,self.D,n)
        self.idx=np.empty(0,dtype=int)
        self.ready=False
    def dense(self):
        z=np.zeros(self.D,complex)
        for k,v in self.A.items():z[k]=v
        return z
    def discovery(self):
        if self.T==0:return None,0
        return chip.make(self.dense()),self.T
    def phase_jobs(self,discovery_counts=None):
        if self.T:
            v=counts_ok(discovery_counts,self.D,self.T)
            self.idx=adaptive.screen(v,self.cut)
        self.ready=True
        if not len(self.idx):return []
        A=self.dense()
        return [(chip.make(A,self.idx,t),self.R) for t in (0,math.pi/2)]
    def decode(self,phase_counts):
        if not self.ready:raise ValueError('run phase_jobs first')
        if len(self.idx)==0:
            if len(phase_counts):raise ValueError('no phase jobs scheduled')
            return Fit(self.idx,np.empty(0,complex))
        if len(phase_counts)!=2:raise ValueError('two complete histograms required')
        z=np.zeros(len(self.idx),complex)
        for j,p in enumerate(phase_counts):
            v=counts_ok(p,2*self.D,self.R)
            z+=1j**j*(v[self.idx]-v[self.idx+self.D])*np.sqrt(self.S*len(self.idx))/self.R
        keep=abs(z)>=self.tau
        return Fit(self.idx[keep],z[keep])
def demo():
    import device
    rng=np.random.default_rng(8891)
    x=rng.integers(4,size=(4096,5))
    x[:,0]=(x[:,1]-x[:,2:].sum(1)+rng.choice(4,len(x),p=[.45,.25,.05,.25]))%4
    n,A=summarize(iter(x),5);session=Program(n,A,5)
    def run(job):
        code,t=job
        if not t:return None
        p,_=device.simulate(code)
        return rng.multinomial(t,p/p.sum())
    jobs=session.phase_jobs(run(session.discovery()))
    fit=session.decode([run(job) for job in jobs])
    print('sampled one model',fit.ids,fit.z)
    cells=np.indices((4,)*5).reshape(5,-1).T
    q=fit.pdf((cells+.5)/4)
    assert q.min()>=-1.e-12 and abs(q.mean()-1.)<1.e-11
    print('mean density over the grid',q.mean())
if __name__=='__main__':demo()
