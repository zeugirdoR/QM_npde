"""General grid variant. QFT per axis, arbitrary non-DC empirical frequencies,
and a compact squared Fourier series for positivity."""
import numpy as np,time,json,math
from pathlib import Path
from scipy.fft import fftn,ifftn
from functools import lru_cache
import adaptive as a
import fast_control,truth
from roots import Grid
from bench import interval
@lru_cache(None)
def conjugates(g):
    idx=np.arange(g.M);r=np.zeros_like(idx)
    for j in range(g.d):r|=((-(idx>>(g.bits*j)))&(g.B-1))<<(g.bits*j)
    idx[0]=g.M
    return r,idx<=r
def spectrum(g,p):return fftn(p.reshape((g.B,)*g.d)).ravel().conj()
def coefficients(g,ids,z):
    rev,_=conjugates(g)
    y=np.zeros(g.M,complex);y[ids]=z;y[rev[ids]]=z.conj()
    real=rev[ids]==ids
    if np.any(real):y[ids[real]]=z[real].real
    return y
def full(g,ids,z):
    y=coefficients(g,ids,z)
    r=fftn(y.reshape((g.B,)*g.d)).real.ravel()
    return (1.+.5*r)**2/(g.M*(1+.25*np.vdot(y,y).real))
def fit(g,X,rng):
    n=len(X);p=g.counts(X)/n
    z=spectrum(g,p);S=g.M*np.sum(p**2);tau=math.sqrt(math.log(g.M)/n)
    rev,valid=conjugates(g)
    idx,T,R=a.proposal(z,S,n,tau,rng,valid)
    ids,w=a.observed(z,S,idx,R,tau,rng)
    return full(g,ids,w),dict(T=T,R=R if len(idx) else 0,k=len(ids),a=len(idx),S=float(S))
def trial(g,law,n,seed,W):
    rng=np.random.default_rng(seed+9);X=truth.data(law,g,n,seed)
    p=g.counts(X)/n;z=spectrum(g,p);S=g.M*np.sum(p**2);tau=math.sqrt(math.log(g.M)/n)
    _,valid=conjugates(g)
    ids,w=a.direct(z,tau,valid);q=full(g,ids,w)
    ref=fast_control.fit(g,X);raw=[]
    base=truth.assess(q,W)['H'];selected=truth.assess(ref,W)['H']
    for j in range(8):
        cand,T,R=a.proposal(z,S,n,tau,rng,valid)
        i,y=a.observed(z,S,cand,R,tau,rng)
        out=full(g,i,y);shot=truth.assess(out,W)['H']
        raw.append([shot,len(i),len(cand),T+2*R*(len(cand)>0),int(len(np.setdiff1d(ids,cand))==0)])
    return dict(seed=seed,law=law,d=g.d,M=g.M,n=n,matched=base,grid=selected,k=len(ids),raw=raw)
def summary(rows):
    print('law, sample size, datasets, circuit H, same Fourier model H, grid selection H, median preparations, mean #returned, proposal coverage')
    for law in [x[0] for x in truth.CASES]+['ALL']:
        for n in (truth.SIZES if law!='ALL' else [0]):
            z=[r for r in rows if law=='ALL' or r['law']==law and r['n']==n]
            val=np.array([np.mean(r['raw'],0) for r in z])
            m=np.array([r['matched'] for r in z]);ref=np.array([r['grid'] for r in z])
            print(law,n,len(z),*np.round([val[:,0].mean(),m.mean(),ref.mean(),np.median(val[:,3]),val[:,1].mean(),val[:,4].mean()],7))
            if law=='ALL':
                print('delta vs matched',interval(val[:,0]-m),'vs grid',interval(val[:,0]-ref))
if __name__=='__main__':
    import sys
    if '--read' in sys.argv:rows=json.loads(Path('general.json').read_text())
    else:
        rows=[]
        for l,(law,d,bits) in enumerate(truth.CASES):
            g=Grid(d,bits);W=truth.continuous_weights(law,g)
            for n in truth.SIZES:
                rows.extend(trial(g,law,n,284501311+l*1000000+n+j*103,W) for j in range(24))
        Path('general.json').write_text(json.dumps(rows,separators=(',',':')))
    summary(rows)
