"""Cross-check the optimized kernel and all one-site formulas."""
import numpy as np
import excitation as ex,pair_scale as ref
from itertools import product
def verify():
    rng=np.random.default_rng(104181);err=0.;ncheck=0
    for N in range(2,14):
        for rep in range(3):
            alpha=rng.uniform(-.6,.6,N)
            a,b=rng.uniform(-1.2,1.2,(2,4))
            for rev in [True,False]:
                x,v=ex.exact(alpha,a,b,rev)
                for j in range(4):
                    edges=[(i,k,a[j],b[j]) for i,k in ex.pairs(N)]
                    y=ref.evolve(alpha,edges[::-1] if rev else edges)
                    err=max(err,max(abs(x[j]-ref.bloch(y))));ncheck+=1
                    if j==3:err=max(err,max(abs(y-v)))
                    if rev:continue
                    for flag in (False,True):
                        local=ex.single_local(alpha,a[j],b[j],flag)
                        err=max(err,max(abs(local-ex.local(alpha,a[j],b[j],flag)[0])))
                        if flag:
                            err=max(err,max(abs(local-ref.dephase(alpha,edges))))
                        if N==2 and not flag:err=max(err,max(abs(local-x[j])))
            g=rng.standard_normal((2,512));basis=np.linalg.qr(g.T)[0].T
            e,t=basis;xx,zz=x[0];theta=.5*np.arctan2(xx,zz);r=np.hypot(xx,zz)
            c,s=np.cos(theta),np.sin(theta)
            q=.5*(1+r)*(c*e+s*t)**2+.5*(1-r)*(c*t-s*e)**2
            err=max(err,max(abs(q-ex.decode(basis,x[0]))))
    assert err<1e-11
    print(ncheck,'compiled schedules, forward and reverse. Maximum error including angle formulas and rotated mixture',err)
if __name__=='__main__':verify()
