"""Supplementary classical rank-controlled estimator and fitted sampler checks."""
from pathlib import Path
import time,json
import numpy as np
import local,truth
from roots import Grid,validation_loss

def trunc(x,rank):
    # Standard tensor-train SVD in ascending bit order, starting with the lowest bit.
    m=len(x).bit_length()-1
    y=x.reshape(1,-1)
    cores=[]
    for _ in range(m-1):
        a=y.reshape(y.shape[0],-1,2).transpose(0,2,1).reshape(y.shape[0]*2,-1)
        U,s,V=np.linalg.svd(a,full_matrices=False)
        r=min(rank,len(s));cores.append(U[:,:r].reshape(-1,2,r).transpose(1,0,2))
        y=s[:r,None]*V[:r]
    cores.append(y.T[:,:,None])
    v=np.ones((1,1))
    for A in reversed(cores):v=np.einsum('slr,xr->xsl',A,v).reshape(-1,A.shape[1])
    v=v.ravel()
    return v*v/(v@v)
def fit(g,X):
    ids=g.labels(X);s=3*len(ids)//4;v=np.bincount(ids[s:],minlength=g.M)
    r=local.unrestricted(local.models(ids[:s],g.M))
    rank=min([k for k in (1,2,3,4,8,16,32,64) if k<=2**(g.m//2)],key=lambda k:validation_loss(trunc(r,k),v))
    q=trunc(local.unrestricted(local.models(ids,g.M)),rank)
    return q,rank

