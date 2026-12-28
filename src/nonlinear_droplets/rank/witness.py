"""Standalone product-mixture representation witness, not a fit benchmark.
Uses exact combinatorial weights for lambda=0, and floating-point validation.
"""
from math import comb, exp, sqrt, log, log2
from itertools import combinations
import numpy as np
from scipy.stats import hypergeom
from pathlib import Path
import json

def spectrum(k, shift=0.):
    """T law under independent uniform k-sets; T law under shifted Born model."""
    n=k*k
    t=np.arange(k+1)
    m=hypergeom.pmf(t,n,k,k)
    assert abs(m.sum()-1)<1.e-10
    u=(1.-t)**2
    z2=(k-1)/(k+1)
    fact=lambda j: np.prod([(k-i)**2/(n-i) for i in range(j)])
    z4=fact(4)+2*fact(3)+fact(2) if k>=4 else sum(m*u*u)
    assert abs(m@u-z2)<1.e-9 and abs(m@(u*u)-z4)<1.e-8
    tilted=m*(u+shift)**2/(z4+2*shift*z2+shift**2)
    assert abs(tilted.sum()-1)<1.e-8
    return m,tilted, z4

def exact(k):
    n=k*k
    labels=list(combinations(range(n),k))
    L=len(labels); incidence=np.zeros((L,n),dtype=np.int16)
    for j,x in enumerate(labels):incidence[j,list(x)]=1
    t=incidence@incidence.T
    root=(1.-t)**2
    pairs=np.array(list(combinations(range(n),2)))
    quad=(incidence[:,pairs[:,0]]*incidence[:,pairs[:,1]])
    framed=1.-incidence@incidence.T+2.*(quad@quad.T)
    assert np.array_equal(framed,root)
    prob=root**2; prob/=prob.sum()
    m,pt,z=spectrum(k)
    # Recover the probabilities of every pair by the sequential quantum route.
    implied=np.zeros_like(prob)
    for j,y in enumerate(pt):
        implied[t==j]=y/(L*comb(k,j)*comb(n-k,k-j))
    error=float(abs(implied-prob).max())
    assert error<1.e-13 and abs(prob.sum(0)-1./L).max()<1.e-13
    signed_rank=int(np.linalg.matrix_rank(1.-t))
    root_rank=int(np.linalg.matrix_rank(root))
    prob_rank=int(np.linalg.matrix_rank(prob))
    assert signed_rank<=n+1 and root_rank<=1+n+comb(n,2)
    return dict(k=k,addresses=L,signed_rank=signed_rank,root_rank=root_rank,
                ordinary_probability_rank=prob_rank,max_pair_error=error)

def draw(k,pt,rng):
    n=k*k
    x=np.sort(rng.choice(n,k,replace=False))
    mask=np.ones(n,dtype=bool);mask[x]=False
    t=rng.choice(k+1,p=pt/pt.sum())
    y=np.sort(np.concatenate((rng.choice(x,t,replace=False),
                           rng.choice(np.flatnonzero(mask),k-t,replace=False))))
    return x,y

def trial(k=20,draws=12000):
    rng=np.random.default_rng(42269)
    base,p,z=spectrum(k)
    f=np.zeros(k+1)
    for _ in range(draws):
        a,b=draw(k,p,rng)
        count=len(np.intersect1d(a,b,assume_unique=True))
        f[count]+=1
    f/=draws
    assert f[1]==p[1]==0 and abs(f-p).max()<.03
    return dict(k=k,draws=draws,exact_disjoint=float(p[0]),measured_disjoint=float(f[0]),
                max_class_error=float(abs(f-p).max()),empirical_class_H=float(np.linalg.norm(np.sqrt(f)-np.sqrt(p))/sqrt(2)))

def verify_constants():
    near=.05; delta=.002; cap=64.
    # Force the displayed rounded constants in the text to be conservative.
    assert (18./19)**20>1./3 and sqrt(2)*near<.071
    retained=(sqrt(1./12-2*.071/63)-.071)**2-delta
    margin=retained/8.-.005
    assert margin>.0004 and sqrt(.0004/(.5*cap**2/delta))>1./51000.
    assert sqrt(2)*.005/sqrt(19./21)<.0075
    return dict(disjoint_after_trimming=retained,corruption_margin=margin)

def run():
    result={'constants':verify_constants(),'dense':[exact(k) for k in [2,3,4]],'sampler':trial(),'scaling':[]}
    for k in [20,64,128,512,1024,4096,16384]:
        n=k*k
        row=dict(k=k,n=n,amplitude_rank_upper=1+n+comb(n,2),
                 log2_product_terms_lower=k/(144*log(2))-log2(51000)-.5*log2(2*k+1))
        if k<=1024:
            m,p,v=spectrum(k)
            _,p2,_=spectrum(k,.005)
            row.update(P_disjoint=float(p[0]),Z4=v,shift_H=float(np.linalg.norm(np.sqrt(p)-np.sqrt(p2))/sqrt(2)))
            assert m[0]>=1./3 and m[1]>=m[0] and v<=4 and row['shift_H']<.0075
        result['scaling'].append(row)
    Path('witness.json').write_text(json.dumps(result,indent=2))
    for key in ('constants','dense','sampler'):print(key,result[key])
    print('k, n, amplitude rank upper, log2 robust mixture lower, H from +.005')
    for row in result['scaling']:
        print(row['k'],row['n'],row['amplitude_rank_upper'],'%.4f'%row['log2_product_terms_lower'],row.get('shift_H','-'))
if __name__=='__main__':run()
