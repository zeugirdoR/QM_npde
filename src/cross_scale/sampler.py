"""Exact classical sampler for both raw addresses of opposite-mode scattering.

All draws returned to the learner are unconditioned. Rejection is internal
to the CPU's random number generator. No quantum measurement is discarded.
The full D-by-D reference exists only in the small verification tests.
"""
import time
import numpy as np
from scipy.fft import fftn, ifftn
from roots import Grid


class Alias:
    """Vose table. Linear preprocessing, constant work per random index."""
    def __init__(self, weights):
        w=np.asarray(weights,float)
        n=w.size
        if n<1 or w.min()<0 or not 0<w.sum()<np.inf:
            raise ValueError('Need nonnegative weights with positive finite sum')
        q=(w*(n/w.sum())).tolist()
        low=[j for j,x in enumerate(q) if x<1.]
        high=[j for j,x in enumerate(q) if x>=1.]
        other=list(range(n))
        while low and high:
            i=low.pop()
            j=high.pop()
            other[i]=j
            q[j]-=1.-q[i]
            (low if q[j]<1. else high).append(j)
        for j in low+high:
            q[j]=1.
        self.q=np.asarray(q)
        self.other=np.asarray(other,np.int64)

    def draw(self,n,rng):
        i=rng.integers(0,len(self.q),size=n,dtype=np.int64)
        return np.where(rng.random(n)<self.q[i],i,self.other[i])


def _addr(g,a,b,sign):
    z=np.zeros_like(a)
    for h in range(0,g.m,g.bits):
        z|=(((a>>h)+sign*(b>>h))&(g.B-1))<<h
    return z


def _components(g,s,t):
    D=g.M
    shape=(g.B,)*g.d
    d=s.copy()
    d[0]+=1
    if not np.linalg.norm(d)>0:
        raise ValueError('The supplied router is singular at s=-e0')
    d/=np.linalg.norm(d)
    r=ifftn(fftn(t.reshape(shape))*fftn(d.reshape(shape))).ravel()
    col=t-2*d[0]*r
    p0=abs(col-s)**2
    e=D*np.vdot(t,t).real
    tail=max(0.,e-np.vdot(col,col).real)
    W1=(D-1)*np.vdot(t,t).real
    W2=4*np.vdot(r,r).real*(d[1:]@d[1:])
    if not abs(p0.sum()+tail-1.)<1.e-9 or tail>2*(W1+W2)+1.e-10:
        raise ArithmeticError('Inconsistent pair law')
    return d,r,p0,tail,W1,W2


def sample(g,s,t,L,rng):
    """Sample z=a+D*b, with a,b in (Z_B)^d in little-endian digit order.

    The pilot root s is real with unit norm. t is the response kernel
    fftn(delta.reshape((B,)*d),norm='forward').ravel(). The rotation
    preserves ||a||, where a=|F s|^2 and delta is the change in a.
    Both signed and nonnegative real pilot roots are supported, except -e0.
    """
    if g.m>31 or L<0 or int(L)!=L:
        raise ValueError('Use a nonnegative integer sample size and at most 31 address bits')
    if np.iscomplexobj(s):
        raise ValueError('Expected a real pilot')
    D=g.M
    s=np.asarray(s,float).ravel()
    t=np.asarray(t,complex).ravel()
    if len(s)!=D or len(t)!=D or not abs(s@s-1.)<1.e-9:
        raise ValueError('Expected two length-D vectors and a normalized pilot')
    L=int(L)
    d,r,p0,tail,W1,W2=_components(g,s,t)
    total=tail+p0.sum()
    out=np.empty(L,np.int64)
    idx=rng.random(L)<tail/total
    todo=np.flatnonzero(idx)
    if len(todo)<L:
        out[~idx]=Alias(p0).draw(L-len(todo),rng)
    if not len(todo):return out
    # On b!=0 the density is |t(a-b)-2r[a]d[b]|². Draw from
    # Q proportional to |t(a-b)|²+4|r[a]d[b]|², then use a factor-2 envelope.
    W=W1+W2
    shift=Alias(abs(t)**2)
    if W2>0:
        pos=Alias(abs(r)**2)
        ref=Alias(d[1:]**2)
    while len(todo):
        # Oversampling only the last bounded batch allows efficient vectorization.
        n=min(262144,max(16,int(np.ceil(len(todo)*2*W/tail))))
        second=rng.random(n)<W2/W
        n2=int(np.count_nonzero(second))
        b=rng.integers(1,D,size=n,dtype=np.int64)
        a=np.empty_like(b)
        a[~second]=_addr(g,shift.draw(n-n2,rng),b[~second],1)
        if n2:
            a[second]=pos.draw(n2,rng)
            b[second]=1+ref.draw(n2,rng)
        x=t[_addr(g,a,b,-1)]
        y=2*r[a]*d[b]
        keep=np.flatnonzero(2*rng.random(n)*(abs(x)**2+abs(y)**2)<abs(x-y)**2)
        count=min(len(keep),len(todo))
        use=keep[:count]
        out[todo[:count]]=a[use]+D*b[use]
        todo=todo[count:]
    return out


def _test():
    rng=np.random.default_rng(1320864)
    errors=[]
    alias_errors=[]
    for g in [Grid(2,2),Grid(3,2),Grid(2,3),Grid(4,2)]:
        shape=(g.B,)*g.d
        D=g.M
        digits=np.array(np.unravel_index(np.arange(D),shape))
        ids=np.ravel_multi_index((digits[:,:,None]-digits[:,None,:])%g.B,shape)
        for i in range(12):
            s=rng.random(D)**2
            if i==0:s[:]=1.
            if i==1:s=np.eye(1,D).ravel()
            if i==2:s=rng.normal(size=D)
            s/=np.linalg.norm(s)
            v=np.fft.ifftn(s.reshape(shape),norm='ortho').ravel()
            a=abs(v)**2
            O,_=np.linalg.qr(rng.normal(size=(D-1,D-1)))
            delta=np.r_[0.,O@a[1:]-a[1:]]
            t=np.fft.fftn(delta.reshape(shape),norm='forward').ravel()
            d,r,p0,tail,W1,W2=_components(g,s,t)
            # Independent spectral calculation includes the full routing matrix.
            M=np.outer(v,v.conj())+np.diag(delta)
            W=np.fft.fftn(M.reshape(shape+shape),axes=range(g.d),norm='ortho')
            W=np.fft.ifftn(W,axes=range(g.d,2*g.d),norm='ortho').reshape(D,D)
            law=abs(W@(np.eye(D)-2*np.outer(d,d)))**2
            x=t[ids[:,1:]]
            y=2*r[:,None]*d[None,1:]
            envelope=abs(x)**2+abs(y)**2
            accept=np.divide(abs(x-y)**2,2*envelope,out=np.zeros_like(envelope),where=envelope>0)
            assert accept.max()<=1+1.e-12
            q=np.column_stack((p0,2*envelope*accept))
            errors.append(abs(q-law).max())
            assert abs(q[:,1:].sum()-tail)<1.e-10
            assert abs(envelope.sum()-W1-W2)<1.e-10
            assert abs(q.sum()-1)<1.e-10
            if np.all(s>=0):assert 2*(W1+W2)<=12*tail+1.e-12
            for w in (p0,abs(t)**2,abs(r)**2,d[1:]**2):
                if w.sum()==0:continue
                tab=Alias(w)
                implied=(tab.q+np.bincount(tab.other,weights=1.-tab.q,minlength=w.size))/w.size
                alias_errors.append(abs(w/w.sum()-implied).max())
            if g==Grid(2,2) and i==3:
                L=400000
                z=sample(g,s,t,L,rng)
                raw=np.bincount(z,minlength=D**2)/L
                tv=abs(raw-law.T.ravel()).sum()/2
                print('Monte Carlo raw-pair TV on',L,'draws',tv,'nonzero b frequency',np.mean(z>=D),'expected',tail)
                assert tv<.016
            if i==0:
                z=sample(g,s,np.zeros(D),1000,rng)
                assert len(z)==1000 and np.all(z<D)
    print('Dense and proposal-law checks',len(errors),'maximum error',max(errors))
    print('Alias checks',len(alias_errors),'maximum error',max(alias_errors))
    assert max(errors)<1.e-10 and max(alias_errors)<1.e-10
    for bits in [12,18]:
        g=Grid(bits//2,2)
        D=g.M
        # All pilot mass lies at even first coordinates. Its only non-DC
        # frequency is the Nyquist index 2 (power 1/2). Rotate it to 1.
        s=(np.arange(D)%2==0)*np.sqrt(2./D)
        delta=np.zeros(D);delta[1:3]=[.5,-.5]
        t=fftn(delta.reshape((g.B,)*g.d),norm='forward').ravel()
        d,r,p0,tail,W1,W2=_components(g,s,t)
        L=65536
        st=time.perf_counter()
        z=sample(g,s,t,L,rng)
        dt=time.perf_counter()-st
        assert z.dtype==np.int64 and len(z)==L and z.min()>=0 and z.max()<D*D
        assert abs(np.mean(z>=D)-tail)<.01
        print('m',bits,'D',D,'L',L,'tail mass',round(tail,8),'sampled',np.mean(z>=D),
              'mean component proposals',round(p0.sum()+2*(W1+W2),6),
              'wall seconds incl. setup',round(dt,5),flush=True)


if __name__=='__main__':_test()
