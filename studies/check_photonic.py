# Independent verification of lossy five-mode predictions. Expand Fock states
# through 22 photons and apply binomial thinning. This is a numerical check.
from pathlib import Path
import numpy as np, json
from math import prod
from functools import lru_cache
with open(Path(__file__).with_name('photonic_programs.json')) as f: cfg=json.load(f)
def tuples(n,k):
    if k==1: yield(n,); return
    for i in range(n+1):
        for t in tuples(n-i,k-1): yield(i,)+t
for record in cfg['programs'][:5]:
    B=np.array(record['B']['real'])+1j*np.array(record['B']['imag'])
    vac=np.linalg.det(np.eye(5)-B@B.conj().T).real**.25
    @lru_cache(None)
    def ampl(t):
        if not any(t): return vac
        i=next(i for i,d in enumerate(t) if d)
        rest=list(t); rest[i]-=1
        val=0j
        for j,n in enumerate(rest):
            if n and B[i,j]!=0:
                d=rest.copy(); d[j]-=1
                val+=B[i,j]*np.sqrt(n/t[i])*ampl(tuple(d))
        return val
    weighted=np.zeros(2)
    eta=.8
    for k in range(4,23,2):
        part=np.zeros(2)
        for t in tuples(k,5):
            if min(t[:3])==0 or max(t[3:])==0: continue
            part+=np.array(t[3:])*prod(t[:3])*abs(ampl(t))**2
        weighted+=part*eta**4*(1-eta)**(k-4)
    ref=record['uniform_efficiency_0.8']
    err=max(abs(np.array(ref['conditional'])*ref['acceptance']-weighted))
    print(record['name'], 'Fock check maximum absolute difference',err)
    assert err<3e-11
