"""Independent small-matrix checks for the PSP parity channel. NumPy only."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from itertools import product,combinations

def gens(m,shift):
    D=1<<m
    rows=np.arange(D*D)
    for i in range(m):
        j=(i+int(shift))%m
        AB=(1<<(m+j))|(1<<i)
        inds=rows[(rows&AB)==(1<<i)]
        others=inds^AB^((1<<j) if shift else 0)
        g=np.zeros((D*D,D*D))
        g[others,inds]=1.
        g[inds,others]=-1.
        yield g

def haar(r):
    # Columns are the images of individual inverse-Haar basis vectors.
    D=len(r);x=r.copy();F=np.eye(D)
    for h in [1<<j for j in range(D.bit_length()-1)]:
        for i in range(0,D,2*h):
            j=i+h;L=np.hypot(x[i],x[j]);c,s=x[i]/L,x[j]/L
            F[[i,j]]=[[c,s],[-s,c]]@F[[i,j]]
            x[i]=L
    return F.T

def adj(u,x):
    return u@x@u.T

def sweep(gs,t):
    n=len(gs[0]);u=idn=np.eye(n)
    for g in gs:
        u=(idn+np.sin(t)*g+(1.-np.cos(t))*g@g)@u
    return u

def odd_lin(gs,t,x):
    g=t*sum(gs)
    return g@x-x@g

def even_quad(gs,t,x):
    g=t*sum(gs)
    a=t*t*(.5*sum(u@u for u in gs)+sum(v@u for u,v in combinations(gs,2)))
    return a@x+x@a.T+g@x@g.T

def experiment(m,t,r,z):
    D=1<<m; x=np.outer(z,z)
    f=haar(r);F=np.kron(f,np.eye(D))
    parity=np.array([(-1)**j.bit_count() for j in range(D)])
    A=np.repeat(parity,D);B=np.tile(parity,D)
    pinB=(x+x*np.outer(B,B))*.5
    P,S=(list(gens(m,y)) for y in [False,True])
    args=list(zip([P,S,P],t))
    sets=[{s:sweep(g,s*u) for s in [-1,1]} for g,u in args]
    def measure(v):
        return np.diag(adj(F,v)).reshape(D,D).sum(1)
    def eval_signs(sa,sb,sc):
        return sets[2][sc]@sets[1][sb]@sets[0][sa]
    even=0.;odd=0.
    for a,b,c in product([-1,1],repeat=3):
        result=adj(eval_signs(a,b,c),x)
        even+=result/8
        odd+=a*b*c*result/8
    for pol in [1,-1]:
        pair=sum(adj(eval_signs(1,s,pol*s),pinB) for s in [1,-1])/2
        np.testing.assert_allclose(measure(pair),measure(even+pol*odd),atol=1.e-13,rtol=0)
    # Direct odd/even channels and their derivatives.
    odd2=even2=cubic=x
    quad=x+sum(even_quad(g,u,x) for g,u in args)
    for (g,u),U in zip(args,sets):
        cubic=odd_lin(g,u,cubic)
        odd2=(adj(U[1],odd2)-adj(U[-1],odd2))/2
        even2=(adj(U[1],even2)+adj(U[-1],even2))/2
    np.testing.assert_allclose(odd2,odd,atol=1.e-13,rtol=0)
    np.testing.assert_allclose(even2,even,atol=1.e-13,rtol=0)
    if not z.reshape(D,D)[1:].any(): # all incoming A amplitudes have even parity
        np.testing.assert_allclose(odd*np.outer(A,A),-odd,atol=1.e-13,rtol=0)
    delta,p=measure(odd),measure(even)
    b=2*m*np.abs(t)
    assert np.abs(delta).sum()<=np.prod(np.minimum(1,b))+1.e-12
    assert np.abs(delta-measure(cubic)).sum()<=np.prod(b)*np.sum(b*b)/6+1.e-12
    assert np.abs(p-measure(quad)).sum()<=np.sum(b**4)/24+sum(i*i*j*j/4 for i,j in combinations(b,2))+1.e-12
    assert np.abs(delta).max()<=1.+1.e-12
    for theta in [-1,-.2,.3,1]:
        Hsq=.5*np.sum((np.sqrt(np.maximum(0,p+theta*delta))-np.sqrt(np.maximum(0,p)))**2)
        assert Hsq<=(2.-np.sqrt(1+theta)-np.sqrt(1-theta))*.5*np.abs(delta).sum()+1.e-12
    return delta,measure(cubic),p

def main():
    rng=np.random.default_rng(8721)
    for m in (2,3):
        D=1<<m
        for j in range(40):
            r=np.sqrt(rng.dirichlet(np.ones(D)))
            z=rng.normal(size=D*D)
            t=rng.uniform(-1.,1.,3)*[1,.1,.01,.001][j%4]
            if j%5==0:z[D:]=0.
            z=z/np.linalg.norm(z)
            delta,cubic,p=experiment(m,t,r,z)
    print('80 random checks passed for B parity, odd and even channels, norm bounds and Hellinger bound.')
    r=np.ones(4)*.5;z=np.zeros(16);z[:2]=np.sqrt(.75),.5
    f0,f1,f2,f3=haar(r).T
    for a,b,c in [(.01,)*3,(.12,)*3,(np.pi/4,)*3,(.3,-.4,.6)]:
        delta,cubic,p=experiment(2,(a,b,c),r,z)
        exact=.5*np.cos(a)*np.sin(a)*np.sin(b)*np.cos(c)**2*np.sin(c)*(
            -np.cos(b)*f0*f2+np.sin(b)**2*(f0*f1-f3*f2))
        np.testing.assert_allclose(delta,exact,atol=1.e-13,rtol=0)
        np.testing.assert_allclose(cubic,a*b*c*np.array([1,1,-1,-1])/8,atol=1.e-13,rtol=0)
        print('angles',a,b,c,'contrast',delta,'TV',.5*np.abs(delta).sum(),'TV cubic residual',.5*np.abs(delta-cubic).sum())
if __name__=='__main__':main()
