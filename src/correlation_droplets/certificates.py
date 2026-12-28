"""Audit all-budget inequalities and sum exact multinomial examples."""
from math import sqrt
import numpy as np
from scipy.stats import binom
import study as sc
from experiment import bound

def audit():
    rows=sc.read('holdout.json')
    a,c,s=np.array([r['bound'] for r in rows]).mean(0)
    h,g=np.array([[r['res'][k] for k in ('reuse','prior_tangent')] for r in rows]).mean(0)
    v=np.mean([(r['bound_D'][1]-r['bound_D'][0])/(256 if r['case']=='curve' else 4096) for r in rows])
    assert s>h>g and c>a and v>0
    print('mean A, mean C(128), mean support lower bound(128)',a,c,s)
    print('mean ideal H and mean classical H',h,g)
    print('mean of [C(D)-A]/D',v)
    # Check if per-data-set shot adaptation is excluded by the separate bounds.
    ok=0;li=[]
    for r in rows:
        A,C,S=r['bound'];H=r['res']['reuse']
        li.append(min(S,H+min(0.,C-A)/128))
        ok+=int(S>=H and C>=A)
    print('individual certificates at 128',ok,'data-dependent budget lower bound',np.mean(li))
    rng=np.random.default_rng(23193);slack=[]
    for _ in range(80):
        q=rng.dirichlet([.5,.5]);a=np.sqrt(rng.dirichlet([.5,.5]))*rng.uniform(.5,1.)
        h=sqrt(1-a@np.sqrt(q))
        for L in range(1,65):
            A,C,S=bound(q,h,a,L)
            k=np.arange(L+1);y=k/L
            E=binom.pmf(k,L,q[0])@np.sqrt(np.maximum(0,1-a[0]*np.sqrt(y)-a[1]*np.sqrt(1-y)))
            slack.append(E-max(h+(C-A)/L,S))
    print('exact binomial checks',len(slack),'minimum slack',min(slack))
    assert min(slack)>-1.e-12
if __name__=='__main__':audit()
