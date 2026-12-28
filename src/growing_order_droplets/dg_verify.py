"""Cross-check the fitted and compiled estimator and its growing leading power."""
from dg_test import *
from dg_compile import Plan
from chain_programs.verify import verify_text
from math import factorial
def verify():
    rng=np.random.default_rng(78452)
    maxerr=0.;tested=0
    for d in [2,3,4,6,9,12,15]:
        X=rng.random((66,d));g=Grid(d,1)
        for cond in (False,True):
            P=Plan(X,conditional=cond);r=P.r
            for t in [.41,np.pi/3,np.pi/2]:
                net=infer(g,X,conditional=cond,t=t);ref=P.exact(t)
                direct=infer(g,X,kind='direct',conditional=cond,t=t)
                maxerr=max(maxerr,max(abs(net-ref)),max(abs(net-direct)))
                assert abs(np.sum(net)-1)<5e-13
                for i in [0,1,12]:
                    z=P.z[i];row=''.join('1' if x<0 else '0' for x in z)
                    p,e=verify_text(P.qasm(i,t),row,[t]*r,0)
                    maxerr=max(maxerr,e,abs(p[0]-(1+np.prod(z)*np.sin(t)**r)/2))
                    tested+=1
            y=P.from_counts(9,7)
            assert abs(y@P.c-2/16)<1e-12
    assert maxerr<5.e-13
    print('Data-to-circuit checks',tested,'maximum absolute error',maxerr)
    for r in [4,6,8,10,16,32,64]:
        # Independently propagate formal Taylor coefficients of each branch
        # of a two-level rotation, then check the first measured power.
        L=r+3;s=np.array([(-1)**(i//2)/factorial(i) if i%2 else 0. for i in range(L)])
        c=np.array([(-1)**(i//2)/factorial(i) if not i%2 else 0. for i in range(L)])
        x=np.zeros(L);x[0]=1.
        left=np.zeros(L)
        for k in range(r):
            y=np.convolve(x,c)[:L];left+=np.convolve(y,y)[:L]
            x=np.convolve(x,s)[:L]
        a=x.copy();b=-x;a[0]+=1;b[0]+=1
        y0=np.convolve(a,a)[:L]+left;y1=np.convolve(b,b)[:L]+left
        # Avoid relative loss of significance when the background overlaps a coefficient.
        assert np.max(abs((y0+y1)[1:]))<1e-9
        moment=(y0-y1)/4
        assert np.max(abs(moment[:r]))<1e-12 and abs(moment[r]-1)<1e-12 and abs(moment[r+2]+r/6)<1e-10
        print('length',r,'first order',np.flatnonzero(abs(moment)>1.e-10)[0],'next coefficient',moment[r+2])
    print('All formal series passed.')
if __name__=='__main__':verify()
