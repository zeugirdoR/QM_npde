"""Data-dependent tilt. All parameters are chosen before the gate run."""
import numpy as np,turns as t

def profile(info,target,a,b,reverse):
    table=t.pairs(info,reverse)
    d=np.maximum(0.,np.dot(t.coeff(a,b,True),table))
    r=np.sin(a)*np.sin(b)*table[-1]
    lo=-1.;hi=1.
    if np.max(abs(r))<1.e-16:return d,r,0.
    # Concave, floored empirical affinity. Bisection includes endpoint solutions to 2^-27.
    for _ in range(28):
        mid=(lo+hi)*.5
        if (target/np.sqrt(np.maximum(d+mid*r,0)+1.e-10/len(d)))@r>0:lo=mid
        else:hi=mid
    return d,r,(lo+hi)*.5

def seq(order,a,b):
    assert order in ('PQ','QP')
    return [(order[0],a),(order[1],b)]

def settings(C,choice):
    order,a,b,blend=choice
    if blend=='fixed':return seq(order,a,b),0.
    d,r,u=profile(C.info(),C.target,a,b,order=='QP')
    return seq(order,a,b),np.arccos(np.clip(float(blend)*u,-1,1))
