"""Coherent search among all 2^(d-1) signed four-bin moment directions.
Use a Walsh transform to simulate the complete readout without a 4^d table."""
import math,time,json
from pathlib import Path
import numpy as np
from gates import rounds
from roots import fwht
import classic

def H(p,q):
    return float(np.linalg.norm(np.sqrt(p)-np.sqrt(q))/math.sqrt(2))
def direction(b,d):
    return np.r_[1,1-2*((int(b)>>np.arange(d-1))&1)]
def scores(X):
    x=(X*4).astype(np.int64);n,d=x.shape;D=1<<(d-1)
    u=(x[:,1:]&1)@(1<<np.arange(d-1))
    phase=x.sum(1)&3
    c=np.bincount(u,weights=np.array([1.,0.,-1.,0.])[phase],minlength=D)
    s=np.bincount(u,weights=np.array([0.,1.,0.,-1.])[phase],minlength=D)
    return fwht(c+1j*s),int((phase%2==0).sum())

def fit(X):
    n,d=X.shape
    z,E=scores(X);D=len(z);a=z.real**2+z.imag**2
    limit=4*n*math.log(4*D/.01)
    ids=np.flatnonzero(a>=limit)
    t=rounds(D)
    W=math.sin((2*t+1)*math.asin(math.sqrt(len(ids)/D)))**2
    z=z[ids]
    hist=np.stack([E+z.real,n-E+z.imag,E-z.real,n-E-z.imag],axis=1)/(2*n)
    assert (hist>=0).all() and np.allclose(hist.sum(1),1.)
    best=np.argmax(abs(z)) if len(ids) else None
    return ids,hist,W,t,best
def single(seed,d,n=1024):
    rng=np.random.default_rng(seed);b=int(rng.integers(1<<(d-1)));h=direction(b,d)
    x=rng.integers(4,size=(n,d));p=np.array([.45,.25,.05,.25])
    z=rng.choice(4,n,p=p)
    x[:,0]=(z-x[:,1:]@h[1:])%4
    return (x+rng.random(x.shape))/4,b,p
def forest_H(f,p,h):
    if not f.factors:return H(p,np.ones(4)/4)
    w=np.fft.fft(np.sqrt(4*p))/4
    m=np.exp(.5j*math.pi*np.arange(4)[None,:,None]*h[:,None,None]*np.arange(4)[None,None,:])
    f0=np.ones(4,complex)
    for i,j,tab in reversed(f.factors):
        u=np.sqrt(tab)/4
        if i<0:f0*=m[j]@u
        else:m[i]*=m[j]@u.T
    a=w@f0
    assert abs(a.imag)<1e-9 and a.real<=1+1e-10
    return float(math.sqrt(max(0.,1.-a.real)))
def check():
    for d in (3,4,6,9):
        X,b,p=single(1276+d,d);x=(4*X).astype(int)
        z,E=scores(X)
        for j in range(len(z)):
            v=x@direction(j,d)%4
            assert np.sum((1j)**v)==z[j] and int(sum((v&1)==0))==E
        if d<=6:
            f=classic.fit(X,2);cells=np.indices((4,)*d).reshape(d,-1).T
            a=4*p[cells@direction(b,d)%4]/len(cells)
            assert abs(H(a,f.pdf((cells+.5)/4)/len(cells))-forest_H(f,p,direction(b,d)))<1.e-10
def experiment(d,seed):
    X,b,p=single(seed,d)
    rng=np.random.default_rng(seed+73615);Q=rng.random((1024,d))
    elapsed=[[],[]]
    for _ in range(3):
        for k in rng.permutation(2):
            a=time.perf_counter_ns()
            if k==0:
                ids,hist,W,t,j=fit(X)
                q=4*hist[j,((4*Q).astype(int)@direction(ids[j],d))%4] if j is not None else np.ones(len(Q))
            else:
                f=classic.fit(X,2);q=f.pdf(Q)
            elapsed[k].append((time.perf_counter_ns()-a)*1.e-6)
            assert q.shape==(len(Q),)
    s=len(ids);base=H(p,np.ones(4)/4)
    # Any pair of distinct signed directions is uniform over phase pairs of equal parity.
    i0,i1=np.where(np.arange(4)[:,None]%2==np.arange(4)[None,:]%2)
    loss=np.array([H(p,hist[k]) if u==b else H(p[i0]/2,hist[k,i1]/2) for k,u in enumerate(ids)])
    risk=W*loss.mean()+(1-W)*base if s else base
    model_H2=W*(loss**2).mean()+(1-W)*base**2 if s else base**2
    best=loss[j] if s else base
    sampler=H(p,W*hist[0]+(1-W)/4) if s==1 and ids[0]==b else None
    return dict(seed=seed,d=d,D=1<<(d-1),s=s,W=W,t=t,hit=bool(s==1 and ids[0]==b),
            model_H=float(risk),model_H2=float(model_H2),sampler=sampler,classical=float(best),
            forest=forest_H(f,p,direction(b,d)),uniform=base,timing=elapsed)
def multi(seed):
    # Four coexisting interactions on a 10-dimensional periodic histogram.
    rng=np.random.default_rng(seed);n=16384;d=10
    true=np.array([0,1,2,4]);A=np.stack([direction(j,d) for j in true])
    # For a uniform x, z0 and three tail parity bits are independent.
    i=np.arange(32);Y=np.c_[i%4,((i%4)[:,None]-2*((i[:,None]>>np.arange(2,5))&1))%4]
    T=(1+.2*((1j**Y).real.sum(1)))/32
    x=rng.integers(4,size=(n,d));idx=rng.choice(32,n,p=T)
    x[:,1:4]=(x[:,1:4]&2)+((idx[:,None]>>np.arange(2,5))&1)
    x[:,0]=(idx%4-x[:,1:].sum(1))%4
    assert np.array_equal(x@A.T%4,Y[idx])
    ids,hist,W,t,j=fit((x+rng.random(x.shape))/4)
    # This test evaluates the actual support for every seed, not just successful fits.
    U=np.arange(1<<(d-1));u=((U[:,None]>>np.arange(d-1))&1)
    phase=np.repeat(np.arange(4),len(u))
    V=np.tile(u,(4,1))
    def feats(b):
        codes=((np.atleast_1d(b)[:,None]>>np.arange(d-1))&1)
        return (phase[:,None]-2*V@codes.T)%4
    M=len(phase)
    p=(1+.2*(1j**feats(true)).real.sum(1))/M
    G=feats(ids);s=len(ids);prior=np.ones(M)/M;H0=H(p,prior)
    if s:
        R=4*hist[np.arange(s),G]/M
        cond=np.array([H(p,r) for r in R.T])
        aq=W*cond.mean()+(1-W)*H0;am=H(p,W*R.mean(1)+(1-W)*prior)
        z=hist@(1j**np.arange(4))
        # Positive linear Fourier estimate, contracted if necessary to keep the density nonnegative.
        projected=(1+2*(((-1j)**G)@z).real/max(1.,2*abs(z).sum()))/M
        assert abs(projected.sum()-1)<1.e-12 and min(projected)>-1.e-14
        linear=H(p,projected.clip(min=0.))
    else:aq=am=linear=H0
    return dict(seed=seed,s=s,matched=bool(np.array_equal(ids,true)),W=W,t=t,uniform=H0,
            model_H=float(aq),sampler=am,classical=linear)
def summary(ans):
    for d in (6,12,18,20):
        z=[r for r in ans['single'] if r['d']==d]
        x=z[0];print('d',d,'D',x['D'],'t',x['t'],'scans',2*x['t']+1,
           'row updates',(2*x['t']+1)*1024,'unique hits',sum(r['hit'] for r in z),'of',len(z))
        for key in ('W','model_H','sampler','classical','forest','uniform'):
            a=[r[key] for r in z]
            print(key, np.mean(a) if all(v is not None for v in a) else 'skip mixture')
        print('median CPU ms including 1024 queries Walsh, forest',np.median(np.median([r['timing'] for r in z],axis=2),axis=0))
    z=ans['multi'];print('4 planted, d 10, n 16384',sum(r['matched'] for r in z),'of',len(z),'matched')
    for key in ('s','t','W','uniform','model_H','sampler','classical'):print(key,np.mean([r[key] for r in z]))
if __name__=='__main__':
    import sys
    check()
    if '--read' in sys.argv:ans=json.loads(Path('search.json').read_text())
    else:
        ans=dict(single=[experiment(d,18970009+1000*d+j) for d in (6,12,18,20) for j in range(24)],
                 multi=[multi(83991510+j) for j in range(32)])
        Path('search.json').write_text(json.dumps(ans,indent=1))
    summary(ans)
