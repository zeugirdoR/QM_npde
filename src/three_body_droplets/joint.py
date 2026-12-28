"""Classical sampler for all three addresses of a real Tucker state.

Input U is a D-by-r isometry. The real unit core y has shape (r,r,r).
No cube of size D**3 is built except in the explicit small-grid tests.
For each batch of shots, contract the first sampled address into y. Sample
the second and third addresses using exact binary prefix mass splitting.
"""
from operator import index
import numpy as np

class Prefix:
    def __init__(self,U,y):
        if np.iscomplexobj(U) or np.iscomplexobj(y):
            raise ValueError('Expected real U and core')
        U=np.asarray(U,dtype=float);y=np.asarray(y,dtype=float)
        if U.ndim!=2 or not min(U.shape):raise ValueError('Expected nonempty basis matrix')
        D,r=U.shape
        if y.shape!=(r,r,r):raise ValueError('Expected core of shape (r,r,r)')
        if not np.isfinite(U).all() or not np.isfinite(y).all():raise ValueError('Nonfinite data')
        if not np.allclose(U.T@U,np.eye(r),rtol=0,atol=1.e-9):raise ValueError('Expected isometry')
        if abs(np.vdot(y,y)-1)>1.e-8:raise ValueError('Expected unit core')
        self.U=U
        self.Y=y.reshape(r,-1)
        self.first=np.maximum(0.,np.einsum('ij,ij->i',U@(self.Y@self.Y.T),U))
        self.first/=self.first.sum()
        # Each symmetric prefix Gram matrix is stored by its upper triangle.
        self.i,self.j=np.triu_indices(r)
        self.scale=np.where(self.i==self.j,1.,2.)
        n=1<<(D-1).bit_length()
        self.n=n
        tree=np.zeros((2*n,len(self.i)))
        for a in range(0,D,256):
            u=U[a:a+256]
            tree[n+a:n+a+len(u)]=u[:,self.i]*u[:,self.j]
        level=n
        while level>1:
            tree[level//2:level]=tree[level:2*level:2]+tree[level+1:2*level:2]
            level//=2
        self.tree=tree

    def first_core(self,a):
        return (self.U[a]@self.Y).reshape((len(a),self.U.shape[1],self.U.shape[1]))

    def second_metric(self,V):
        return (V@V.transpose(0,2,1))[:,self.i,self.j]*self.scale

    def third_metric(self,V,b):
        z=np.einsum('bi,bij->bj',self.U[b],V)
        return z[:,self.i]*z[:,self.j]*self.scale

    def split(self,node,W):
        left=np.maximum(np.einsum('ij,ij->i',self.tree[2*node],W),0.)
        right=np.maximum(np.einsum('ij,ij->i',self.tree[2*node+1],W),0.)
        return left,right

    def descend(self,W,rng):
        node=np.ones(len(W),dtype=np.int64)
        for _ in range(self.n.bit_length()-1):
            left,right=self.split(node,W)
            total=left+right
            if np.any(total<=0):
                raise ArithmeticError('Conditional prefix has zero floating-point mass')
            node=2*node+(rng.random(len(W))>=left/total)
        if np.any(node-self.n>=len(self.U)):raise ArithmeticError('Sampled an empty prefix')
        return node-self.n

    def draw(self,shots,rng):
        shots=index(shots)
        if shots<0:raise ValueError('Negative shot count')
        out=np.empty((shots,3),dtype=np.int64)
        cdf=np.cumsum(self.first);cdf/=cdf[-1]
        for start in range(0,shots,256):
            x=out[start:start+256]
            a=x[:,0]=np.searchsorted(cdf,rng.random(len(x)),side='right')
            V=self.first_core(a)
            b=x[:,1]=self.descend(self.second_metric(V),rng)
            x[:,2]=self.descend(self.third_metric(V,b),rng)
        return out

def sample(U,y,shots,rng):
    """Return independent raw triples as an integer array of shape (shots,3).

    Preparation takes O(D r^2 + r^4) time and O(D r^2 + r^3) space
    including the core. Per shot costs O(r^3 + (1+r^2) log D).
    The caller supplies an instance of numpy.random.Generator.
    """
    return Prefix(U,y).draw(shots,rng)

def _all(T,W):
    # Multiply conditional masses down every possible path for small references.
    mass=np.ones((len(W),1));level=1
    while level<T.n:
        nodes=np.tile(np.arange(level,2*level),len(W))
        a,b=T.split(nodes,np.repeat(W,level,axis=0))
        p=np.divide(a,a+b,out=np.zeros_like(a),where=a+b>0).reshape(len(W),level)
        mass=np.stack((mass*p,mass*(1-p)),axis=-1).reshape(len(W),2*level)
        level*=2
    return mass[:,:len(T.U)]

def check(U,y,rng):
    D=len(U);T=Prefix(U,y)
    f=np.einsum('ai,bj,ck,ijk->abc',U,U,U,y,optimize=True)
    direct=f*f
    V=T.first_core(np.arange(D))
    p=T.first[:,None]*_all(T,T.second_metric(V))
    V=np.repeat(V,D,axis=0);b=np.tile(np.arange(D),D)
    predicted=p[:,:,None]*_all(T,T.third_metric(V,b)).reshape(D,D,D)
    assert abs(predicted.sum()-1)<1.e-10
    err=np.max(abs(predicted-direct))
    assert err<1.e-10
    for count in (0,1,513):
        x=sample(U,y,count,rng)
        assert x.shape==(count,3) and np.issubdtype(x.dtype,np.integer)
        assert np.all((0<=x)&(x<D)) and np.all(direct[tuple(x.T)]>0)
    return err

def main():
    from time import perf_counter
    from roots import Grid
    import triad,truth
    rng=np.random.default_rng(1918235);errs=[]
    for D in (1,2,3,4,7,8,13,16):
        for r in sorted({1,min(D,3),D}):
            for _ in range(3):
                U=np.linalg.qr(rng.normal(size=(D,r)),mode='reduced')[0]
                y=rng.normal(size=(r,r,r));y/=np.linalg.norm(y)
                errs.append(check(U,y,rng))
            y=np.zeros((r,r,r));y[0,r-1,0]=1.
            errs.append(check(np.eye(D,r),y,rng))
    for g in [Grid(1,2),Grid(2,2),Grid(3,1)]:
        for _ in range(4):
            s,b=[np.sqrt(rng.dirichlet(np.ones(g.M))) for j in range(2)]
            C=triad.Circuit(g,s,b).compress()
            errs.append(check(C.basis,C.core(.77),rng))
    print('Independent dense comparisons',len(errs),'maximum joint probability error',max(errs))
    print('Raw sampling uses all triples, with no rejections.')
    print('One warmup then 5 timed runs. From a given basis and core. Time in milliseconds.')
    for case,d,bits,seed in [('mixture',4,3,712940261+1400000+4096),('joint',6,2,712940261+2100000+4096)]:
        g=Grid(d,bits);N=4096;shots=4096
        X=truth.data(case,g,N,seed)
        C=triad.learn(g,X).compress()
        tau=0.375;U=C.basis;y=C.core(tau)
        times=[]
        for i in range(6):
            t=perf_counter();T=Prefix(U,y);p=perf_counter()
            x=T.draw(shots,rng);end=perf_counter()
            assert x.shape==(shots,3) and np.all((0<=x)&(x<g.M))
            if i:times.append(np.array([p-t,end-p,end-t])*1000)
        print(case,'D',g.M,'N',N,'seed',seed,'tau',tau,'r',U.shape[1],'shots',shots)
        print('basis+core bytes',U.nbytes+y.nbytes,'packed tree bytes',T.tree.nbytes,
              'raw words bytes',x.nbytes,'median prep, draw, total',np.round(np.median(times,axis=0),3))
if __name__=='__main__':main()
