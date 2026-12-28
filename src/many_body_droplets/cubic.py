"""Classical polynomial proxy through order three, and sign controls."""
from itertools import combinations
import numpy as np,rewrite as r,study as sc,truth,turns as tr, sys
from functools import lru_cache
from experiment import comp,average,H,angles
@lru_cache(None)
def cycles(d):
    bits=[]
    for i in range(d):bits.extend([(1<<i)^(1<<((i+1)%d)),1<<i])
    bybit={}
    for j,h in enumerate(bits):bybit.setdefault(h,[]).append(j)
    pairs=[];triples=[]
    for j,h in enumerate(bits):
        pairs += [(i,j) for i in bybit[h] if i<j]
    for i in range(d):
        spec=[2*i,2*i+1,2*((i+1)%d)+1]
        triples.append(tuple(sorted(spec)))
    if d==3:triples.append((0,2,4))
    return pairs,triples
def series(f,a,b):
    # Compute the diagonal probability expansion, excluding degree >=4.
    d=f.g.d;s=f.s;spec=f.specs(a,b)
    def apply(i,z):return spec[i][4]*r.proj(f.g,z,spec[i])
    def sign(i,word):
        j=i//2
        return (1.-2*((word>>j)&1))*(1.-2*((word>>((j+1)%d))&1) if i%2 else 1.)
    def bit(i):
        j=i//2;return (1<<j) ^ (0 if i%2 else 1<<((j+1)%d))
    single=[apply(j,s) for j in range(2*d)]
    q2=s*s+sum(x*(x-spec[i][4]*s) for i,x in enumerate(single))
    pairs,triples=cycles(d)
    for i,j in pairs:
        q2+=2*(single[i]*single[j]+sign(j,bit(i))*s*apply(j,single[i]))
    delta=np.zeros_like(s)
    for i,j,k in triples:
        ij=sign(j,bit(i))*apply(j,single[i])
        ijk=sign(k,bit(i)^bit(j))*apply(k,ij)
        ik=sign(k,bit(i))*apply(k,single[i])
        jk=sign(k,bit(j))*apply(k,single[j])
        delta+=2*(s*ijk+ij*single[k]+ik*single[j]+jk*single[i])
    assert abs(q2.sum()-1)<1e-10 and abs(delta.sum())<1e-10
    return q2,delta
def positive(x):
    a=np.maximum(0.,x);return a/a.sum()
def approx(f,a,b):
    q2,z=series(f,a,b);return positive(q2+z)
