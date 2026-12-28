"""Distinguish a conditional identifiability obstruction from a fixed-bias counterexample."""
import numpy as np
from roots import Grid
import router_gates as gates,fast_ab,overlap as o
from routed import legacy
def hell(p,q):return np.linalg.norm(np.sqrt(p)-np.sqrt(q))/np.sqrt(2)
def law(g,t,mode):
    D=g.M;chi=1.-2.*((np.arange(D)//(D//g.B))&1)
    s=(1+t*chi)/np.sqrt(D*(1+t*t))
    v=np.fft.ifftn(s.reshape((g.B,)*g.d),norm='ortho').ravel()
    q=fast_ab.law(g,s,mode,True)
    T=gates.dense(g,s,mode,True)
    x=gates.decode(g,np.arange(D**2))
    assert abs(v[0]-1/np.sqrt(1+t*t))<1e-12 and abs(v[D//2]-t/np.sqrt(1+t*t))<1e-12
    assert max(abs(np.bincount(x,weights=abs(T.T.ravel())**2)-q))<1.e-12
    r=abs(T[:,1:])**2
    return np.dot(q,chi)/np.dot(s*s,chi),hell(s*s,q),r.sum()
def check():
    g=Grid(2,2);D=g.M
    a=np.array([9,1]*(D//2));b=10-a
    u=legacy(a);v=legacy(b)
    assert max(abs(u+v))<1.e-12
    for mode in ('AB','wide'):
        diff=np.max(abs(gates.dense(g,u,mode,False)-gates.dense(g,v,mode,False)))
        plus=abs(gates.dense(g,u,mode,True))**2
        minus=abs(gates.dense(g,v,mode,True))**2
        assert diff<1.e-12 and max(abs((plus-minus).ravel()))<1.e-12
        print(mode,'sign-pair state error',diff,'H / 2',hell(a/a.sum(),b/b.sum())/2)
    for mode in ('AB','BA','weak'):
        c=np.prod([o.ab(t)[0] for j,t in o.sequence(mode,g.m)])
        slope=2-c.real
        print(mode,'predicted slope',slope)
        for gg in (Grid(3,1),Grid(2,2),Grid(3,2),Grid(2,3)):
            est,h,resid=law(gg,1.e-5,mode)
            est=(est+law(gg,-1.e-5,mode)[0])*0.5
            print(gg,'slope',est,'residual/t²',resid/1.e-10)
            assert abs(est-slope)<1.e-8
        print('t=0.1, 4x4: response ratio, H, residual probability',law(g,.1,mode))
if __name__=='__main__':check()
