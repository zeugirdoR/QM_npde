"""Common paired comparisons and prior tuning convention."""
import numpy as np,study as sc
def H(p,q):return float(np.linalg.norm(np.sqrt(p)-np.sqrt(q))/np.sqrt(2))
def angles(method,d,choice):
    denom=d if method=='shrink' else np.sqrt(d)
    return tuple(v/denom for v in choice[method])
def average(rows,k):return np.mean([z['res'][k] for z in rows])
def comp(rows,key,base):
    y=np.array([z['res'][key]-z['res'][base] for z in rows])
    return sc.interval(rows,key,base),[int(sum(y<-1e-12)),int(sum(abs(y)<=1e-12)),int(sum(y>1e-12))]
