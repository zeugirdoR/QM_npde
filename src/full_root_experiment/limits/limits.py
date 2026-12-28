"""Numerical checks of the bounds in LIMITS.md. Uses only NumPy."""
from itertools import combinations, product
from math import asin, sqrt, sin, ceil, comb, floor, log2
import numpy as np

def root(p):
    return np.sqrt([1.-p,p])

def density(p):
    x=root(p)
    return np.outer(x,x)

def one(n):
    assert n>=3
    p=min(floor(sqrt(n)),(n-1)//2)/n
    u=ceil(n/2)/n
    l=sqrt(p*(1-p)/(u*(1-u)))
    a=1-p-l*(1-u); b=p-l*u
    assert np.linalg.norm(density(p)-a*density(0)-b*density(1)-l*density(u))<1.e-13
    h=lambda t:sqrt(n*(1.-t)*(1.+n*t))/(n+1)
    L=abs(h(p)-a*h(0)-b*h(1)-l*h(u))/(1+abs(a)+abs(b)+l)
    U=sin(.5*asin(1/sqrt(n+1)))
    assert 0<L<=U
    if n<=10000:
        theta=np.arcsin(np.sqrt(np.arange(n+1)/n))
        answer=np.arcsin(np.sqrt((np.arange(n+1)+1)/(n+1)))
        assert abs(np.max(np.abs(np.sin(answer-theta-asin(U))))-U)<1.e-12
    return L,U

def multi(M,N):
    m=N//4; L=M-1
    H=np.sqrt(np.add.outer(np.arange(m+1),np.arange(m+1)))
    # Check the conditional negativity of H in a difference basis.
    W=np.eye(m+1)[:,1:]-np.eye(m+1)[:,[0]]
    assert np.linalg.eigvalsh(W.T@H@W).max()<0
    assert np.linalg.matrix_rank(H)==m+1
    rows=[np.zeros(L,dtype=int)]
    for size in (1,2):
        for labels in combinations(range(L),size):
            for vv in product(range(1,m+1),repeat=size):
                row=np.zeros(L,dtype=int);row[list(labels)]=vv
                rows.append(row)
    c=np.stack(rows);q=len(rows)
    assert q==1+(M-1)*m+comb(M-1,2)*m*m
    assert np.all(c.sum(axis=1)<=2*m) and N-2*m>=2*m
    features=[]
    for i,j in combinations(range(L),2):
        for u,v in product(range(m+1),repeat=2):
            features.append(np.sqrt((c[:,i]+u)*(c[:,j]+v))/N)
    A=np.stack(features,axis=1)
    s=np.linalg.svd(A,compute_uv=False)
    assert np.linalg.matrix_rank(A)==q
    # Approximate terminal root with uniform trace error eps and D memory dimensions.
    # Rank-D^2 approximation residual is bounded above by eps in each entry.
    lower=np.linalg.norm(s[M*M:])/sqrt(A.size) if q>M*M else 0.
    print(M,N,m,q,int(np.linalg.matrix_rank(A)),ceil(.5*log2(q)),f'{s[-1]:.4g}',f'{lower:.5g}')

def binary(n):
    m=n//2;t=np.arange(m+1)/n
    x=t[:,None]+t[None,:];G=np.sqrt(x*(1-x))
    e=np.linalg.eigvalsh(G)
    assert np.all(e[:-1]<0) and e[-1]>0
    return len(e),e[-2]
if __name__=='__main__':
    print('one copy: n, CPTP lower, unitary upper, ratio')
    for n in [3,4,10,16,100,1000,10000,100000,1000000,100000000]:
        L,U=one(n)
        print(n,f'{L:.9g}',f'{U:.9g}',f'{L/U:.6g}')
    print('M N m prefix_count rank min_qubits sigma_min error_bound_if_D_equals_M')
    for M,N in [(3,12),(4,12),(8,12),(16,8),(4,16)]:multi(M,N)
    print('binary N, rank, largest negative eigenvalue')
    for n in [2,3,4,5,8,12,16,20]:
        r,e=binary(n);print(n,r,f'{e:.6g}')
