import numpy as np
import model as m
from roots import Grid
from scipy.linalg import expm
def check():
    rng=np.random.default_rng(131136);errs=[];gaps=[];ranks=[];deltas=[];slope=[];caps=[];cnt=0
    for g in [Grid(2,2),Grid(3,2),Grid(2,3),Grid(2,4),Grid(4,2)]:
        for i in range(5):
            s=rng.uniform(.1,1,g.M);s/=np.linalg.norm(s);h=rng.dirichlet(np.ones(g.M))
            P,r=m.planes(g,s,h);a,z=m.tangent(g,s,h);e=m.Engine(g,s)
            M=np.outer(z,a)-np.outer(a,z);j=m.bands(g)
            M[np.equal.outer(j,j)]=0;M[0]=0;M[:,0]=0
            F=sum(t*(np.outer(p,q)-np.outer(q,p)) for p,q,t in P)
            gaps.append(np.max(abs(F*r-M)))
            assert np.max(abs(F+F.T))<1.e-10
            for step in [.02,.33,1.,2.]:
                rot=m.rotation(P,step);delta=m.change(a,rot)
                deltas.append(np.max(abs(expm(step*F)@a-a-delta)))
                T=m.dense(g,s,rot);q=e.evaluate(rot)
                errs.append(max(abs(q-m.fold(g,T))))
                eta=np.sum(a[1:]**2)
                hd=np.linalg.norm(np.sqrt(q)-s)/np.sqrt(2)
                caps.append(hd/np.sqrt(2*eta));cnt+=1
                if step==1:ranks.append([g.M,int(np.sum(abs(delta)>1.e-13)),np.linalg.matrix_rank(T,tol=1.e-12)])
            fun=lambda t:m.val(m.fold(g,m.dense(g,s,m.rotation(P,t))),h)
            step=2.e-5
            slope.append(abs((fun(step)-fun(-step))/(2*step)+r))
    print('checks',cnt,'max skew reconstruction error',max(gaps),'matrix exponential error',max(deltas))
    print('FFT vs dense',max(errs),'max derivative discrepancy for H^2',max(slope),'max fraction of pair bound',max(caps))
    print('D, correction rank, output amplitude rank',ranks[::5])
    assert max(caps)<=1+1.e-10 and max(errs)<1.e-10 and max(slope)<1.e-8 and max(gaps)<1.e-12 and max(deltas)<1.e-12
    for g in [Grid(2,1),Grid(2,2),Grid(3,3)]:
        s=np.ones(g.M)/np.sqrt(g.M);assert not m.planes(g,s,np.ones(g.M)/g.M)[0]
    print('Uniform-input checks passed')
if __name__=='__main__':check()
