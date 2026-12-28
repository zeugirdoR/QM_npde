"""Exact contraction of the two-pass memory circuit. No truncation or rejection."""
import numpy as np
def tensors(seq):
    m=(len(seq)+1)//2
    assert [j for j,G in seq]==list(range(m))+list(range(m-2,-1,-1))
    out=[]
    for j in range(m):
        U=seq[j][1].reshape(2,2,2,2)
        if j==m-1:
            A=U.sum(axis=2).transpose(0,2,1).reshape(2,4,1)
        else:
            V=seq[-1-j][1].reshape(2,2,2,2)
            A=np.einsum('yaxl,sryb->slrab',U,V).reshape(2,4,4)
        if j==0:A=A[:,:2,:] # Initial memory input fixed to zero, final output retained.
        out.append(A/np.sqrt(2.))
    return out

def state(cores):
    v=np.ones((1,1))
    for A in reversed(cores):v=np.einsum('slr,xr->xsl',A,v).reshape(-1,A.shape[1])
    return v

def right_env(cores):
    right=[np.ones((1,1))]
    for A in reversed(cores):
        right.append(sum(z@right[-1]@z.T for z in A))
    assert abs(np.trace(right[-1])-1)<1.e-9
    return right[::-1]

def sample_path(cores,right,rng,forced=None):
    # Draw bits conditionally or return the probability of one requested bit path.
    left=np.eye(2);x=0;prob=1.
    for j,A in enumerate(cores):
        nextL=[z.T@left@z for z in A]
        p=np.array([np.sum(B*right[j+1]) for B in nextL])
        assert min(p)>-1.e-10 and abs(sum(p)-1)<1.e-9
        p=np.maximum(p,0.);p/=sum(p)
        bit=int(rng.random()>=p[0]) if forced is None else (forced>>j)&1
        x+=bit<<j;prob*=p[bit]
        if p[bit]<=0:return forced,0.
        left=nextL[bit]/p[bit]
    return x,prob
