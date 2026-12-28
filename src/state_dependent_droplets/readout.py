"""Exact row streaming, exact joint sampling and bounded-error table compression."""
import numpy as np
from scipy.fft import fftn,ifftn
import live as l, model as m
from roots import Grid
def rows(g,s,b,Y):
    """Uncompressed calculation with linear storage, any depth."""
    sh=(g.B,)*g.d
    d=s.copy();d[0]+=1;d=l.norm(d)
    indices=np.arange(g.M)
    neg=sum(((-((indices>>(j*g.bits))&(g.B-1)))&(g.B-1))<<(j*g.bits) for j in range(g.d))
    F=fftn(s.reshape(sh))
    for k in indices:
        h=tuple((int(k)>>(j*g.bits))&(g.B-1) for j in range(g.d))
        z=Y[0]*l.move(g,s[neg],h)+Y[1]*l.move(g,b[neg],h)
        v=ifftn(F*fftn(z.reshape(sh))).ravel()
        yield k,v-2*d*(v@d),l.move(g,neg,h)
def stream(g,s,b,Y):
    out=np.zeros(g.M)
    for _,row,ids in rows(g,s,b,Y):out[ids]+=abs(row)**2
    return out
def draw(A,B,shots,rng):
    # First sample each row's marginal. Grouped draws share the conditional distribution.
    mass=np.sum(((A.T@(B@B.T))*A.T.conj()).real,axis=1).clip(min=0.)
    assert abs(mass.sum()-1)<1.e-9
    D=A.shape[1]
    n=rng.multinomial(shots,mass/mass.sum())
    out=np.empty(shots,dtype=np.int64)
    start=0
    for i in np.flatnonzero(n):
        w=abs(A[:,i]@B)**2
        out[start:start+n[i]]=i+D*rng.choice(D,size=n[i],p=w/w.sum())
        start+=n[i]
    assert start==shots
    rng.shuffle(out)
    return out
def compress(A,B,tol=1.e-6):
    # Optimize over real subspaces for the second register. Certify using the removed norm.
    Q,R=np.linalg.qr(B.T,mode='reduced')
    Z=A.T@R.T
    vals,V=np.linalg.eigh((Z.conj().T@Z).real)
    rotated=(Z@V).T[::-1]
    mass=np.sum(abs(rotated)**2,axis=1)
    assert abs(mass.sum()-1)<1.e-9
    tail=np.r_[np.cumsum(mass[:0:-1])[::-1],0.]
    k=np.flatnonzero(tail<=tol*tol*(2-tol*tol))[0]+1
    err=np.sqrt(tail[k-1]/(1+np.sqrt(1-tail[k-1])))
    return rotated[:k]/np.sqrt(mass[:k].sum()),(V[:,::-1][:,:k].T@Q.T),err
def small():
    rng=np.random.default_rng(608662)
    errors=[]
    for g in [Grid(1,3),Grid(2,2),Grid(3,2),Grid(2,3)]:
        for t in [1,2,5,10]:
            for i in range(3):
                s=l.norm(rng.random(g.M));b=l.norm(rng.random(g.M))
                z=l.vector(g,s,b,eta=.53,rounds=t)
                A,B=l.factors(g,s,b,z)
                T=A.T@B;q=l.fold(g,A,B)
                alt=stream(g,s,b,z)
                err=max(abs(q-alt));ref=m.fold(g,T)
                counts=draw(A,B,128,rng);assert len(counts)==128
                assert np.all((counts>=0)&(counts<g.M**2))
                for tol in [1.e-6,1.e-4,.02]:
                    a,c,bound=compress(A,B,tol)
                    h=np.linalg.norm(np.sqrt(l.fold(g,a,c))-np.sqrt(q))/np.sqrt(2)
                    assert h<bound+5.e-10 and bound<=tol
                errors.append((err,max(abs(q-ref))))
    print('Independent linear-memory and dense laws',len(errors),'max errors',np.max(errors,0))
    print('Validated',3*len(errors),'truncation bounds')
    assert np.max(errors)<1.e-10
if __name__=='__main__':small()
