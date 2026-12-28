"""Independent amplitude, sector, marginal, dephasing and sampling checks."""
from pairs import *
from dataclasses import replace
import pair_gaussian as ref
from itertools import product

def core():
    rng=np.random.default_rng(4451743);err={k:0. for k in ['conditional','marginals','all_pairs','product','mid','deph','mean_symmetry']}
    def chk(k,p,q):err[k]=max(err[k],float(np.max(abs(p-q))))
    for m,b in [(3,1),(4,2),(6,3),(8,1),(9,3),(12,3)]:
        g=Grid(m//b,b);D=g.M
        for phase in [1,2]:
            for L in [1,3,m]:
                s=Spec('quantum',float(rng.uniform(.1,1.5)),float(rng.choice([0.,1.,2.])),L,phase)
                a=Law(g,s)
                for _ in range(6):
                    x=int(rng.integers(D));y=D-1-x if _<2 else int(rng.integers(D))
                    q=a.conditional(x,y);v=ref.dense(x,y,m,b,s.a,s.u,L,phi=np.pi*phase/2)
                    chk('conditional',q,v)
                    if L==1:
                        bits=((np.arange(D)[:,None]>>np.arange(m))&1)
                        p=Law(g,replace(s,mode='marg')).conditional(x,y)
                        chk('marginals',q@bits,p@bits)
                if m<=6:
                    pp=rng.uniform(.15,.85,size=m)
                    p=np.where(((np.arange(D)[:,None]>>np.arange(m))&1)>0,pp,1-pp).prod(1)
                    chk('product',a.exact(p),p)
                    if m==4:
                        p=rng.dirichlet(np.full(D,.5))
                        true=sum(p[i]*p[j]*ref.dense(i,j,m,b,s.a,s.u,L,phi=phase*np.pi/2) for i in range(D) for j in range(D))
                        chk('all_pairs',a.exact(p),true)
                        bits=(np.arange(D)[:,None]>>np.arange(m))&1
                        other=sum(p[i]*p[j]*a.conditional(i,j)[np.arange(D)^i^j] for i in range(D) for j in range(D))
                        chk('mean_symmetry',.5*(true+other)@bits,p@bits)
    g=Grid(2,1)
    for phase in [1,2]:
        for L in [1,2,3]:
            for k in ['mid','deph']:
                s=Spec(k,.71,0,L,phase);a=Law(g,s)
                x,y=1,2
                allv=[ref.dense(x,y,2,1,s.a,s.u,L,p[:L],p[L:] or None,phi=phase*np.pi/2) for p in product(range(4),repeat=L if k=='mid' else 2*L-1)]
                chk(k,np.mean(allv,0),a.conditional(x,y))
    assert max(err.values())<1.e-11,err
    print('Exact checks',err)
    g=Grid(4,1);p=np.zeros(16);p[0]=p[15]=.5
    for phase in [1,2]:
        a=Law(g,Spec(phase=phase));c=a.exact(p);d=Law(g,Spec('deph',phase=phase)).exact(p)
        print('phi units',phase,'TV to histogram',np.abs(c-p).sum()/2,'TV to dephased',np.abs(c-d).sum()/2,'means',c@((np.arange(16)[:,None]>>np.arange(4))&1))
    g=Grid(3,2);D=g.M;p=rng.dirichlet(.5*np.ones(D))
    X,Y=rng.choice(D,(2,200000),p=p)
    for mode in MODES:
        op=Law(g,Spec(mode,.33,1.,1 if mode=='marg' else 3,1))
        q=op.exact(p);z=op.sample(X,Y,923891);test=np.bincount(z,minlength=D)/len(X)
        assert np.all(((z^X)&~(X^Y))==0)
        H=dist(q,test)
        print('sampler',mode,H)
        assert H<.012
if __name__=='__main__':core()
