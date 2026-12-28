"""Hidden parity stress test and the nine earlier continuous-grid cases."""
from droplet import *
import trials,truth
def hidden(d,n,a,seed):
    rng=np.random.default_rng(seed);g=Grid(d,1);r=order(d)
    S=rng.choice(d,r,replace=False);mask=int(sum(1<<S));a=a*int(rng.choice([-1,1]))
    bits=rng.integers(0,2,size=(n,d),dtype=np.int8)
    bits[:,S[-1]]=np.bitwise_xor.reduce(bits[:,S[:-1]],axis=1)^(rng.random(n)>((1+a)/2))
    X=.5*(bits+rng.random((n,d)))
    return g,X,(1.+a*character(g,mask))/g.M,mask,a
def rows(part):
    base=31307103940 if part=='main' else 32410281841
    return [dict(case='hidden'+str(d),d=d,n=n,a=a,part=part,seed=base+1000000*d+100*n+int(a*10)*100000+i)
                for d in [6,9,12,15] for n in [256,4096] for a in [.2,.8] for i in range(32)]
def ordinary(part):
    base=36310810840 if part=='main' else 37711486843
    return [dict(case=k,d=d,b=b,n=n,seed=base+j*1000000+n+1011*i,part=part)
            for j,(k,d,b) in enumerate(trials.CASES) for n in truth.SIZES for i in range(24)]
def old(r):
    g=Grid(r['d'],r['b'])
    X,W=trials.sample(r['case'],g,r['n'],r['seed'])
    return g,X,W
def data(r):
    if 'a' in r:
        g,X,p,mask,a=hidden(r['d'],r['n'],r['a'],r['seed'])
        return g,X,np.sqrt(p)
    g,X,W=old(r)
    return g,X,W.mean(0)
