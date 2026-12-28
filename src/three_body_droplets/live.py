"""Adaptive projector pulses. The classical path simulates exactly the same circuit."""
from functools import lru_cache
import numpy as np
from scipy.fft import fftn, ifftn, rfftn,irfftn
import sectors as st
from roots import Grid
def shifts(g,masked=True):
    z=(0,)*g.d
    yield z,1.
    if masked:
        for j in range(g.d):
            for t in (-1,1):
                yield z[:j]+(t,)+z[j+1:],-1/(2*g.d)
def move(g,u,h):
    return np.roll(u.reshape((g.B,)*g.d),h,axis=tuple(reversed(range(g.d)))).ravel()
def idx(g,h):
    return sum((x%g.B)<<(i*g.bits) for i,x in enumerate(h))
def norm(b):
    return b/np.linalg.norm(b)
def initial(g):
    ans=np.zeros((2,g.M),complex);ans[0,0]=1
    return ans
def vector(g,s,b,eta=.125,rounds=2,frozen=False,masked=True):
    """Coefficient arrays for the exact finite pulse. No probability lookup or fit within a round."""
    shape=(g.B,)*g.d
    fft=lambda a:fftn(a.reshape(shape)).ravel()
    ifft=lambda a:ifftn(a.reshape(shape)).ravel()
    F=[fft(x) for x in (s,b)]
    G=np.empty((2,2,g.M),complex)
    c=ifft(F[0].conj()*F[0]).real
    for j in range(2):
        for k in range(2):G[j,k]=fft(c*ifft(F[j].conj()*F[k]).real)
    def gram(x):
        f=np.stack([fft(v) for v in x])
        return np.stack([ifft(np.sum(z*f,axis=0)) for z in G])
    y=initial(g)
    a=np.zeros_like(y);a[1,0]=1
    for _ in range(rounds):
        p=initial(g) if frozen else y.copy()
        gp=gram(p);overlap=gp[1,0].conj()
        v=[a+(sign*1j-1)*overlap*p for sign in (1,-1)]
        gv=[gram(u) for u in v]
        for h,w in shifts(g,masked):
            for j,sign in enumerate((1,-1)):
                turn=np.expm1(1j*sign*eta*w/2)
                proj=np.stack([move(g,x,h) for x in v[j]])
                grow=np.stack([move(g,x,h) for x in gv[j]])
                y+=turn*np.vdot(grow,y)*proj
    assert abs(np.vdot(y,gram(y))-1)<2.e-9
    return y
def factors(g,s,b,Y,route=True):
    """Rows in A, B give the amplitude matrix A.T @ B."""
    ids=np.flatnonzero(np.any(Y!=0,axis=0))
    coord=[tuple((k>>(g.bits*j))&(g.B-1) for j in range(g.d)) for k in ids]
    B=np.stack([move(g,s,h) for h in coord])
    A=Y[0,ids,None]*B+Y[1,ids,None]*np.stack([move(g,b,h) for h in coord])
    if route:
        d=s.copy();d[0]+=1;d=norm(d)
        B-=2*(B@d)[:,None]*d
    return A,B
def fold(g,A,B):
    """All outcome cells. Real second factors permit triangular real FFTs."""
    assert np.isrealobj(B)
    axes=tuple(range(1,g.d+1))
    sh=(g.B,)*g.d
    def fft(y):return rfftn(y.reshape((-1,)+sh),axes=axes)
    tot=0
    Re=np.ascontiguousarray(A.real);Im=np.ascontiguousarray(A.imag)
    for i in range(len(A)):
        for j in range(i,len(A),32):
            k=slice(j,j+32)
            a=Re[k]*Re[i]+Im[k]*Im[i]
            if i==j:a[0]*=.5
            tot+=np.sum(fft(a)*fft(B[k]*B[i]).conj(),0)
    q=irfftn(2*tot,s=sh).ravel()
    if abs(q.sum()-1)>1.e-8 or q.min()<-1.e-10:raise ArithmeticError('Invalid distribution')
    q=q.clip(min=0);return q/q.sum()
def law(g,s,b,**opts):
    return fold(g,*factors(g,s,b,vector(g,s,b,**opts)))
def fit(g,X,eta=.125,rounds=2,frozen=False,backend=None,ratio=32768):
    s,b,_,_=st.pilots(g,X);b=norm(b)
    if backend is None:return law(g,s,b,eta=eta,rounds=rounds,frozen=frozen)
    import live_gates
    program=live_gates.build(g,s,b,eta=eta,rounds=rounds,frozen=frozen)
    shots=int(g.M*ratio)
    counts=np.asarray(backend(program,shots))
    if counts.shape!=(g.M,) or counts.dtype.kind not in 'iu' or counts.min()<0 or counts.sum()!=shots:
        raise ValueError('Every measured word must contribute to exactly one cell')
    return counts/shots
