"""Randomized direct comparisons. Circuit verification lives in il_gates.py."""
import numpy as np
import il_gates as gates,interleaved as il,memory as hm,op,hm_graph,twopop as tp,dynamic as dy,il_linear
from rc_verify import forward
def pairlist(m,second):
    D=1<<m
    for i in range(m):
        j=(i+int(second))%m
        x=np.array([p for p in range(D*D) if not p&(1<<(m+j)) and p&(1<<i)])
        yield x,x^((1<<(m+j))|(1<<i)|((1<<j) if second else 0))
def run():
    err={};rng=np.random.default_rng(927449)
    def check(k,u,v):err[k]=max(err.get(k,0.),float(np.max(abs(u-v))))
    for m in range(2,7):
        D=1<<m;W=np.array([[(-1.)**((k&j).bit_count()) for j in range(D)] for k in range(D)])
        for index in range(10):
            r,b=np.sqrt(rng.dirichlet(np.ones(D)*2,2))
            U=rng.normal(size=(min(6,D-1),D));U-=(U@r)[:,None]*r;U/=np.linalg.norm(U,axis=1)[:,None]
            ax=tp.Axis(r,U,rng.uniform(.01,1.,len(U)),256);F=dy.Frame(r)
            t=il.P[0];angles=il.P[1:];Xv,Xs=dy.seed(ax,b,t)
            X=hm.Data(F,Xv[0],Xs[0])
            a,d=rng.uniform(-.8,.8,2) if index>0 else (.003,.001)
            C=index%4+1
            J=il.Joint(X);out=J.channels(a,d,C)
            A=forward(m,*angles[:2]);B=forward(m,*angles[2:]);P=hm_graph.phase(m)
            Z=W*((W*(P*A[:,0]))@B)
            seed=Z*X.w[:,None];seed[0]=P*X.a
            seed=sum(gates.op._operators(D,il.THETA))@seed
            check('preparation',seed,J.x)
            T=F.apply(np.eye(D))
            exact=T@gates._direct(seed,a,d,C)
            check('A',out['net'],(exact**2).sum(1))
            J.out(a,d,C);check('B',J.marginal()[1],(exact**2).sum(0));check('amplitudes',J.scratch,exact)
            path=seed.ravel()**2
            lin=seed.ravel().copy()
            for _ in range(C):
                for stage,z in enumerate([a,d]):
                    c,s=np.cos(z)**2,np.sin(z)**2
                    for i,j in pairlist(m,stage):
                        path[i],path[j]=c*path[i]+s*path[j],s*path[i]+c*path[j]
                        lin[i]-=z*seed.ravel()[j];lin[j]+=z*seed.ravel()[i]
            check('fully dephased',T**2@path.reshape(D,D).sum(1),out['pop'])
            # Explicitly separate paths by the parity change of the two registers.
            sign=np.array([(-1.)**k.bit_count() for k in range(D)])
            pair=sign[:,None]*sign[None,:];Bsign=np.broadcast_to(sign,(D,D))
            parity=np.zeros(D)
            for ga in [-1,1]:
                for gb in [-1,1]:
                    y=np.zeros((D,D))
                    for ia in [-1,1]:
                        for ib in [-1,1]:
                            group=seed*((Bsign==ia)&(pair==ib))
                            y+=gates._direct(group,a,d,C)*((Bsign==ia*ga)&(pair==ib*gb))
                    parity+=((T@y)**2).sum(1)
            check('parity dephasing',parity,out['even'])
            approx,_,_=il_linear.approximate(X,(a,d,C),cut=m)
            q=((T@lin.reshape(D,D))**2).sum(1);check('linear compressed',approx,q/q.sum())
            for cut in [0,1,2]:
                qa,bd,_=il_linear.approximate(X,(a,d,C),cut=cut)
                assert np.linalg.norm(np.sqrt(qa)-np.sqrt(out['net']))/np.sqrt(2.)<bd+1e-10
            eps=1.e-6;V,S=dy.seed(ax,b,[eps,-eps]);pred=[]
            for i,tau in enumerate((eps,-eps)):
                x=tau/t;adj=(angles[0]*x,angles[1],angles[2]*x,angles[3])
                R=il.Joint(hm.Data(F,V[i],S[i]),il.THETA*x,adj)
                pred.append(R.out(a*x*x,d*x*x,C))
            kb=(ax.weights(.01)*(U@b))@U
            check('ignorance slope',2*((np.sqrt(pred[0])-np.sqrt(pred[1]))@b)/eps,4*(r@b)*(b@kb))
    print('50 randomized systems, m=2..6, 1..4 cycles')
    for k,e in err.items():
        print(k,'%.6g'%e)
        assert e < (1e-7 if k=='ignorance slope' else 2.e-11),k
if __name__=='__main__':run()
