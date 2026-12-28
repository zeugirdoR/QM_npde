"""Streaming-friendly density decoder. Requires NumPy only."""
import numpy as np
def from_counts(R,counts):
    """R has N+1 weighted rows, counts maps bitstrings or integer outputs to counts."""
    n=len(R)-1
    M=np.zeros((n+1,n+1))
    for key,count in counts.items():
        if isinstance(key,str):y=int(key.replace(' ',''),2)
        else:y=int(key)
        if y<0 or y>=1<<n or count<0:raise ValueError('Invalid measurement')
        v=np.array([1.]+[1.-2.*((y>>i)&1) for i in range(n)])
        M+=count*np.outer(v,v)
    if M[0,0]<=0:raise ValueError('Empty sample')
    q=np.einsum('ij,ij->j',R,(M/M[0,0])@R)
    if q.min() < -1.e-10 or abs(q.sum()-1)>1.e-9:raise ArithmeticError('Invalid weighted basis')
    q=np.maximum(q,0.)
    return q/q.sum()
