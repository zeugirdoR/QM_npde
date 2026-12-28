"""A reusable classical index for the fixed-shape compact multivariate kernel.
Query cost includes enumerating empty as well as occupied candidate grid cells.
Run on whitened rows, with scalar support radius h. No approximation in the
moment formula. Counts are work proxies and are not hardware timings.
"""
from itertools import product
import numpy as np
from math import pi,lgamma,log
def squared(A):
    return np.einsum('ij,ij->i',A,A)

class Grid:
    def __init__(self,X,h):
        X=np.asarray(X,float)
        if X.ndim!=2 or not min(X.shape) or not np.isfinite(X).all() or h<=0:
            raise ValueError('Use a nonempty finite n by d array and h>0')
        self.n,self.d=X.shape
        self.h=h
        self.scale=np.exp(lgamma(self.d/2+3)-log(2)-self.d/2*log(pi)-self.d*log(h))
        self.s=h*max(1.,self.n*h**self.d)**(-1/(self.d+1))
        groups={}
        for i,cell in enumerate(np.floor(X/self.s).astype(int)):
            groups.setdefault(tuple(cell),[]).append(i)
        self.cells={}
        for idx,rows in groups.items():
            center=(np.array(idx)+.5)*self.s
            Y=X[rows]-center
            r=squared(Y)
            self.cells[idx]=(Y,Y.sum(axis=0),r.sum(),r@r,r@Y,Y.T@Y)
    def evaluate(self,z):
        z=np.asarray(z,float)
        h,s=self.h,self.s
        lo=np.floor((z-h)/s).astype(int)
        hi=np.floor((z+h)/s).astype(int)
        total=0.
        inspected=full=boundary=0
        for idx in product(*(range(a,b+1) for a,b in zip(lo,hi))):
            inspected+=1
            cell=self.cells.get(idx)
            if cell is None: continue
            Y,sy,sr,srr,sry,M=cell
            v=z-(np.array(idx)+.5)*s
            m=np.abs(v)
            a=np.maximum(m-s*.5,0)
            if a@a>h*h: continue
            b=m+s*.5
            if b@b<=h*h:
                c=h*h-v@v
                total+=len(Y)*c*c-2*c*sr+srr+4*c*(v@sy)-4*(v@sry)+4*(v@M@v)
                full+=1
            else:
                total+=np.sum(np.maximum(0.,h*h-squared(Y-v))**2)
                boundary+=len(Y)
        return total/(h**4*self.n),np.array([inspected,full,boundary])
    def pdf(self,z):
        return self.scale*self.evaluate(z)[0]

def run():
    rng=np.random.default_rng(23984)
    print('dimension rows built-cells queries avg-candidates avg-fully-used avg-boundary-rows max-abs-normalized-error')
    for d in [1,2,3,4]:
        for n in [4096,65536]:
            X=rng.random((n,d))
            h=n**(-1/(d+4))
            G=Grid(X,h)
            counts=[]
            errors=[]
            for z in rng.uniform(0.,1.,(64,d)):
                a,cost=G.evaluate(z)
                check=np.mean(np.maximum(0.,1-squared(X-z)/h**2)**2)
                counts.append(cost)
                errors.append(abs(check-a))
            print(d,n,len(G.cells),len(errors),*np.mean(counts,axis=0),max(errors),flush=True)
            assert max(errors)<1.e-12
if __name__=='__main__': run()
