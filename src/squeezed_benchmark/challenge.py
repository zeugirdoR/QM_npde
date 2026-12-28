"""A bounded laboratory score. No trials or blocks are dropped."""
import numpy as np
from math import sqrt,log,exp
from four import lower,H,upper
N=10**6
h=.03
B=30e-6
L=lower(N,h)
# A radial clipping argument in the integration by parts proof.
Lcap=2*L/(1+2*L/B+sqrt(1+4*L/B))
floor=1.2309e-6
assert floor<Lcap
def draw_truth(rng):
    # The CDF of beta/h is (1+x+sin(pi*x)/pi)/2 on [-1,1].
    u=rng.random(4)
    a,b=-np.ones(4),np.ones(4)
    for _ in range(60):
        x=(a+b)/2
        left=(1+x+np.sin(np.pi*x)/np.pi)/2 < u
        a=np.where(left,x,a); b=np.where(left,b,x)
    return h*(a+b)/2
def log_factor(estimate,truth):
    d=estimate-truth
    loss=min(B,d@H@d)
    return log((2*B-loss)/(2*B-floor))
def effective_score(terms):
    # Pass if this is at most threshold(len(terms)), or equivalently sum(terms)>=log(20).
    return 2*B-(2*B-floor)*exp(np.mean(terms))
def threshold(blocks):
    return 2*B-(2*B-floor)*exp(log(20)/blocks)
if __name__=='__main__':
    print('Unbounded-score Bayes lower, capped-score lower, rounded floor',L,Lcap,floor)
    print('Bell expectation upper',upper(N,h))
    for blocks in [1000,2000,4000,10000]:
        print('blocks, threshold for effective score',blocks,threshold(blocks))
    rng=np.random.default_rng(41)
    beta=draw_truth(rng)
    terms=[log_factor(beta,beta)]*4000
    assert abs(effective_score(terms))<1e-17
    assert abs(log((2*B-threshold(4000))/(2*B-floor))*4000-log(20))<1e-11
    print('Perfect-score and threshold checks passed. No laboratory data used.')
