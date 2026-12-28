"""32D continuous stress tests, including scoring without a global grid."""
from pathlib import Path
import json,time
import numpy as np
import droplet,classic
B=4;D=32
NOISE=np.array([.68,.16,.10,.06])
def sample(law,n,rng):
    a=rng.integers(B,size=(D,n))
    if law=='tree':
        for j in range(1,D):a[j]=(a[(j-1)//2]+rng.choice(B,n,p=NOISE))%B
    elif law=='two':
        a[-1]=(a[0]+a[4]+rng.choice(B,n,p=NOISE))%B
    else:raise ValueError(law)
    return ((a+rng.random(a.shape))/B).T

def pdf(law,X):
    a=np.asarray(B*X.T,dtype=int)
    if law=='two':return B*NOISE[(a[-1]-a[0]-a[4])%B]
    y=np.ones(a.shape[1])
    for j in range(1,D):y*=B*NOISE[(a[j]-a[(j-1)//2])%B]
    return y

def forest_draw(m,n,rng):
    z=rng.integers(B,size=(D,n))
    for i,j,t in m.factors:
        c=np.cumsum(t/B,axis=-1)[...,:-1]
        if i>=0:c=c[z[i]]
        z[j]=(rng.random((n,1))>=c).sum(1)
    return ((z+rng.random(z.shape))/B).T

def H(law,m,seed,n=32768):
    # Stratify the mixture (p+q)/2 equally. Estimation stays bounded even in tails.
    rng=np.random.default_rng(seed)
    def integrand(x):
        a=pdf(law,x);b=m.pdf(x);assert np.all(a+b>0)
        return (np.sqrt(a)-np.sqrt(b))**2/(a+b)
    a=integrand(sample(law,n,rng))
    y=m.draw(n,rng) if isinstance(m,droplet.Model) else forest_draw(m,n,rng)
    b=integrand(y)
    h=np.sqrt((a.mean()+b.mean())*.5)
    se=np.sqrt((a.var(ddof=1)+b.var(ddof=1))/n)/(4*h)
    return float(h),float(se)

def run():
    z=[]
    for i,law in enumerate(['tree','two']):
        for j in range(8):
            seed=55124+100*i+j;rng=np.random.default_rng(seed)
            X=sample(law,4096,rng);q=rng.random((1024,D))
            scores={};probes={}
            for k in rng.permutation(['hist','shots','collision','forest']):
                tick=time.perf_counter_ns()
                m=classic.fit(X,2) if k=='forest' else droplet.fit(X,2,k,rng=seed+26)
                probes[k]=m.pdf(q);ms=(time.perf_counter_ns()-tick)*1.e-6
                h,se=H(law,m,seed+700)
                scores[k]=dict(H=h,SE=se,ms=ms,size=m.size,
                               rules=m.rules if k!='forest' else len(m.edges))
                if k=='shots':scores[k]['resources']=m.resources
            assert np.allclose(probes['collision'],probes['hist'],rtol=1e-9,atol=1e-12)
            assert abs(scores['collision']['H']-scores['hist']['H'])<1e-10
            z.append(dict(seed=seed,law=law,stats=scores))
        Path('large.json').write_text(json.dumps(z,indent=1))
        print('Completed',law,flush=True)
    report(z)
def report(z):
    for law in ['tree','two']:
        w=[u for u in z if u['law']==law]
        for key in ['hist','collision','shots','forest']:
            u=[r['stats'][key] for r in w]
            print(law,key,'mean H %.6f max SE %.6f median ms %.3f median entries %.1f'%(
             np.mean([v['H'] for v in u]),max(v['SE'] for v in u),np.median([v['ms'] for v in u]),np.median([v['size'] for v in u])))
    print('Missing dependency population H at uniform forecast',np.sqrt(1-np.sqrt(NOISE/B).sum()))
if __name__=='__main__':run()
