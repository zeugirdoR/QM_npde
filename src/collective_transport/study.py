"""Paired sector experiments on a previously tested suite and disjoint observations."""
from pathlib import Path
import numpy as np,sys,json,time
from scipy.stats import t
import sectors as st
from roots import Grid
def interval(rows,key,base):
    groups={}
    for r in rows:groups.setdefault((r['case'],r['n']),[]).append(r['res'][key]-r['res'][base])
    x=np.array(list(groups.values()));u=x.var(axis=1,ddof=1)/x.shape[1]
    if not np.any(u):return np.repeat(x.mean(),3)
    se=np.sqrt(u.sum())/len(u);df=u.sum()**2/np.sum(u*u/(x.shape[1]-1));h=t.ppf(.975,df)*se
    return np.array([x.mean(),x.mean()-h,x.mean()+h])
def tangent(g,s,b,t=.375):
    # Initial zero-column velocity for the pure projector score. J_s e0=-s.
    ss=st.translations(g,s);bb=st.translations(g,b)
    c=ss@s;d=bb@s;w=np.r_[1.,np.full(2*g.d,-1/(2*g.d))]
    k=(s@b)*((w*c**3)@bb-(w*d*c**2)@ss)
    return st.norm2(s+t*k)
from concurrent.futures import ProcessPoolExecutor
def read(path):return json.loads(Path(path).read_text())
