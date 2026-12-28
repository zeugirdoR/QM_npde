"""Large-dimensional conditional stress test of a restricted, exactly solvable routing model."""
from pathlib import Path
import json,time,math
import numpy as np
from functools import lru_cache
from dataclasses import dataclass
import classic,learner,check
from roots import Grid
L=256;N=1024;ALPHA=.01
@lru_cache(maxsize=8)
def bank(d):
    # Every vector uses every coordinate. First sign positive chooses one per conjugate pair.
    rng=np.random.default_rng(196331+d)
    a=set()
    while len(a)<L:a.add((1,)+tuple(rng.choice([-1,1],size=d-1)))
    return np.array(sorted(a),float)
@dataclass
class Fiber:
    h:object
    p:np.ndarray
    def pdf(self,X):
        if self.h is None:return np.ones(len(X))
        bins=(X*4).astype(np.int32)
        return 4*self.p[(bins@self.h)%4]
    def draw(self,d,size,rng):
        x=rng.integers(4,size=(size,d))
        if self.h is None:return x
        z=rng.choice(4,size=size,p=self.p)
        x[:,0]=(z-x[:,1:]@self.h[1:])%4
        return x
def fit(X,D):
    n=len(X);x=np.floor(4*X)
    label=(x@D.T).astype(np.int32)&3
    # Absolute value of the first cyclic characteristic moment.
    z=np.hypot((label==0).sum(0)-(label==2).sum(0),(label==1).sum(0)-(label==3).sum(0))/n
    j=z.argmax()
    if z[j]<=2*math.sqrt(math.log(4*len(D)/ALPHA)/n):return Fiber(None,np.full(4,.25))
    return Fiber(D[j].astype(np.int32),np.bincount(label[:,j],minlength=4)/n)
def data(d,mode,seed,N=N):
    rng=np.random.default_rng(seed);D=bank(d)
    h=D[rng.integers(len(D))].astype(np.int32)
    if mode=='outside':
        while True:
            h[1:]=rng.choice([-1,1],size=d-1)
            if not np.any(np.all(D==h,axis=1)):break
    p=np.array([.45,.25,.05,.25]) if mode!='null' else np.full(4,.25)
    law=Fiber(h,p)
    x=law.draw(d,N,rng)
    return (x+rng.random(x.shape))/4,law
def Hfiber(truth,f):
    if f.h is None or np.array_equal(f.h,truth.h):return check.H(truth.p,f.p)
    # A distinct sign vector shares the parity, and its other bit is uniform conditional on truth.
    i,j=np.where(np.arange(4)[:,None]%2==np.arange(4)[None,:]%2)
    return check.H(truth.p[i]/2,f.p[j]/2)
def Hforest(truth,forest):
    # A length-four Fourier expansion and four tree contractions compute the full affinity.
    if not forest.factors:return check.H(truth.p,np.full(4,.25))
    h=truth.h;d=len(h)
    w=np.fft.fft(np.sqrt(4*truth.p))/4
    messages=np.exp((.5j*np.pi)*np.arange(4)[None,:,None]*h[:,None,None]*np.arange(4)[None,None,:])
    f=np.ones(4,complex)
    for i,j,t in reversed(forest.factors):
        u=np.sqrt(t)/4
        if i<0:f*=messages[j]@u
        else:messages[i]*=messages[j]@u.T
    a=w@f
    assert abs(a.imag)<1.e-9 and a.real<=1.+1.e-10
    return float(np.sqrt(max(0.,1.-a.real)))
def test():
    rng=np.random.default_rng(90338)
    for d in (3,4,5,6):
        g=Grid(d,2);x=np.array([[(i>>2*j)&3 for j in range(d)] for i in range(g.M)])
        h=np.r_[1,rng.choice([-1,1],size=d-1)];y=(x@h)%4
        t=Fiber(h,np.array([.45,.25,.05,.25]))
        z=t.draw(d,512,rng)
        n=np.bincount(z@(1<<(2*np.arange(d))),minlength=g.M)
        p=n/n.sum();c=learner.transform(g,np.sqrt(p));u=np.arange(g.M)
        # The coset label is K-K_0 h. Distinct cosets have orthogonal output tags.
        key=((x-x[:,:1]*h)%4)@(1<<(2*np.arange(d)))
        pools=np.argsort(key,kind='stable').reshape(-1,4)
        assert np.all(np.diff(key[pools],axis=1)==0)
        # Exact incoherent sum over the reference labels using batched inverse FFTs.
        q=np.zeros(g.M)
        for k in range(0,len(pools),24):
            ids=pools[k:k+24];C=np.zeros((g.M,len(ids)),complex)
            C[ids,np.arange(len(ids))[:,None]]=c[ids]
            q+=(abs(learner.transform(g,C,True))**2).sum(1)
        f=Fiber(h,np.bincount(z@h%4,minlength=4)/len(z))
        assert np.max(abs(q-f.pdf((x+.5)/4)/g.M))<1.e-12
        other=h.copy();other[1]*=-1
        alt=Fiber(other,np.array([.2,.1,.5,.2]))
        p0=t.pdf((x+.5)/4)/g.M
        assert abs(Hfiber(t,alt)-check.H(p0,alt.pdf((x+.5)/4)/g.M))<1.e-12
        forest=classic.fit((z+.5)/4,2)
        assert abs(Hforest(t,forest)-check.H(p0,forest.pdf((x+.5)/4)/g.M))<1.e-10
    print('Coset prediction, forest and alternative scores checked through 6 dimensions.',flush=True)
def run():
    test();rows=[]
    for d in (16,32,48):
        D=bank(d)
        for mode in ('in','outside','null'):
            for j in range(24):
                seed=1668211+10000*d+j+1000*('in','outside','null').index(mode)
                X,T=data(d,mode,seed);rng=np.random.default_rng(seed+326);Y=rng.random((1024,d))
                times=[[],[]];out=[None,None]
                for _ in range(3):
                    for k in rng.permutation(2):
                        start=time.perf_counter_ns();out[k]=fit(X,D) if k==0 else classic.fit(X,2)
                        val=out[k].pdf(Y)
                        times[k].append((time.perf_counter_ns()-start)*1.e-6)
                f,a=out
                rows.append(dict(seed=seed,d=d,mode=mode,selected=f.h is not None,hit=np.array_equal(T.h,f.h),H=Hfiber(T,f),forest=Hforest(T,a),time=times))
            u=rows[-24:]
            print(d,mode,'selected',sum(z['selected'] for z in u),'correct',sum(z['hit'] for z in u),'mean H',np.mean([z['H'] for z in u]),np.mean([z['forest'] for z in u]),'medians ms',np.median(np.median(np.array([z['time'] for z in u]),2),0),flush=True)
    Path('high.json').write_text(json.dumps(rows,indent=1))
if __name__=='__main__':run()
