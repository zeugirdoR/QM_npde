"""Growth on synthetic dense roots, many released bits, and raw samples."""
import numpy as np
import correlation as co,estimator as est,ladder,truth
from roots import Grid
def main():
    rng=np.random.default_rng(241466)
    for m in (6,8,10,12,14):
        D=1<<m;s=rng.random(D);s/=np.linalg.norm(s);b=rng.random(D)
        # Direct projection at each level. The normalized root is a conditional block average.
        c=co.W(s);ids=np.array([0]);path=[];inverse=[]
        for j in range(m+1):
            q=c[ids]**2;q/=q.sum()
            path.append(int(sum(q>1.e-14)));inverse.append(round(1./(q@q),3))
            if j<m:ids=np.r_[ids,ids^(1<<(m-1-j))]
        u,mask=co.coarse(s,m//2-1);P=co.Plan(u,b)
        y=P.h[:,None]*P.c;rank=[]
        def stats():return int((co.local(y)>1.e-14).sum(1).min())
        rank.append(stats())
        for i,d,t in P.specs(1.):
            co.apply(y,i,d,t);rank.append(stats())
        print('m',m,'D',D,'R',len(y),'nested ranks',path,'effective final',inverse[-1],flush=True)
        print('  Growth from masked root, min rank over arms',rank,'amplitudes',y.size,'bytes',y.nbytes,flush=True)
        assert path[-1]>=.99*D and rank[-1]>rank[0]
    g=Grid(2,2);X=truth.data('curve',g,256,71403);fit=est.learn(X,2)
    y=fit.raw(300000,rng);words=y@np.array([1,g.M,g.M**2])
    hist=dict(zip(*np.unique(words,return_counts=True)))
    q=fit.from_counts(hist);r=fit.from_counts({format(a,'012b'):v for a,v in hist.items()})
    assert np.array_equal(q,r)
    print('300000 raw samples, maximum absolute decoded error',max(abs(q-fit.law())))
    assert max(abs(q-fit.law()))<.003
if __name__=='__main__':main()
