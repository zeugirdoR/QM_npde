"""All distinct-total-momentum transitions, equally weighted in the edge norm.

law(g,s,w,s2,tau,r=None) returns (probabilities, Hellinger error bound).
The bound is deterministic for sector truncation in exact arithmetic. It does
not include floating point error. See uniform.md for derivation and conventions.
"""
import numpy as np
from scipy.fft import fftn,ifftn
from roots import Grid


def _coeffs(tau,kappa,a,b,c,A0,B0,ga,gb):
    """Integrate a common product plus two coefficients per retained sector.

    The derivative is affine in these variables. A scaled Taylor action
    evaluates the corresponding exponential without building a square matrix.
    """
    x=np.zeros((2,len(a)+1),dtype=complex)
    ns=max(1,int(np.ceil(abs(tau/kappa)*2)))
    step=tau/(ns*kappa)
    for _ in range(ns):
        z=x.copy()
        for n in range(1,33):
            # The constant source participates only in the first derivative.
            source=float(n==1)
            A=source*ga+z[0,0]+a@z[0,1:]+c@z[1,1:]
            B=source*gb+z[1,0]+c.conj()@z[0,1:]+b@z[1,1:]
            f=z[0,0]+z[0,1:];h=z[1,0]+z[1,1:]
            z[0,0]=-B;z[1,0]=A
            z[0,1:]=source*B0+c.conj()*f+b*h
            z[1,1:]=-source*A0-a*f-c*h
            z*=step/n
            x+=z
            if np.max(abs(z))<1.e-17:break
        else:raise ArithmeticError('Taylor action did not converge')
    return x


def law(g,s,w,s2,tau,r=None):
    """Run the uniform graph with a learned direction and a refitted pilot.

    s and s2 are nonnegative real roots of unit norm. w is the uncentered
    real validation tangent, e.g. (1-eps)*s*sqrt(h/((1-eps)*s*s+eps/D)).
    The full masked generator has Frobenius norm sqrt(2). r is the number
    of within-sector subtractions retained, not a cut on sector support.
    """
    D=g.M
    if r is None:r=D
    if int(r)!=r or r<0:raise ValueError('r must be a nonnegative integer')
    r=min(D,int(r))
    if not np.isfinite(tau):raise ValueError('Expected a finite pulse area')
    for y in (s,w,s2):
        if not np.isrealobj(y) or np.size(y)!=D or not np.isfinite(y).all():
            raise ValueError('Real finite vectors with D entries required')
    s,w,S=(np.asarray(x,dtype=float).ravel() for x in (s,w,s2))
    for y in (s,S):
        if y.min()<0 or abs(y@y-1)>1.e-10:raise ValueError('Normalized nonnegative pilot required')
    sh=(g.B,)*g.d
    ax=tuple(range(-g.d,0))
    def fft(x):
        return fftn(x.reshape((-1,)+sh),axes=ax).reshape(x.shape)
    def inv(x):
        return ifftn(x.reshape((-1,)+sh),axes=ax).reshape(x.shape)
    def corr(x,y):return inv(fft(x)*fft(y).conj())
    h=w-s*(w@s);scale=np.linalg.norm(h)
    if tau==0 or scale<1.e-14*max(1.,np.linalg.norm(w)):return S*S,0.
    h/=scale
    v,u,V=(inv(x)*np.sqrt(D) for x in (s,h,S))
    p=abs(v)**2
    a=corr(p,p).real.clip(min=0.)
    b=corr(abs(u)**2,p).real.clip(min=0.)
    c=corr(v.conj()*u,p)
    alpha=v.conj()*V
    A0=corr(alpha,alpha)
    B0=corr(u.conj()*V,alpha)
    kappa=np.sqrt(1.-np.sum(a*b-(c*c).real))
    if not 1/np.sqrt(2)-1.e-10<=kappa<=1+1.e-10:raise ArithmeticError('Normalization bound failed')
    block=abs(c.imag)+np.sqrt(np.maximum(0,a*b-c.real**2))
    order=np.argsort(-block,kind='stable')
    chosen=order[:r]
    bound=0. if r==D else min(1.,abs(tau)*block[order[r]]/(np.sqrt(2)*kappa))
    ga=(s@S)**2;gb=(h@S)*(s@S)
    x=_coeffs(tau,kappa,a[chosen],b[chosen],c[chosen],A0[chosen],B0[chosen],ga,gb)
    f=s*x[0,0]+h*x[1,0]
    d=S.copy();d[0]+=1.;d/=np.linalg.norm(d)
    ell=s-2*d*(d@s)
    # Character orthogonality eliminates all cross-terms between distinct
    # shifted diagonals. Stream them twice to retain linear workspace.
    L=np.arange(D)[None,:];phase=np.exp(-2j*np.pi*np.arange(g.B)/g.B)
    def batches():
        for start in range(0,r,32):
            j=slice(start,min(r,start+32));k=chosen[j,None]
            ids=np.zeros((len(k),D),dtype=int);angle=np.zeros_like(ids)
            for shift in range(0,g.m,g.bits):
                t=(k>>shift)&(g.B-1);l=(L>>shift)&(g.B-1)
                ids|=((l+t)&(g.B-1))<<shift
                angle+=l*t
            chi=phase[angle&(g.B-1)]
            diag=(x[0,1:][j,None]*v[ids]+x[1,1:][j,None]*u[ids])*v.conj()
            yield chi,fft(diag)/D
    R=np.zeros(D,complex);q=np.zeros(D);fd=fft(d)
    for chi,t in batches():
        q+=D*(abs(t)**2).sum(0)
        R+=(chi*inv(fft(t)*fd)).sum(0)
    e=np.zeros(D);e[0]=1.
    A=np.stack([-S,f,-2*R]);B=np.stack([e,ell,d])
    for i in range(3):
        for j in range(i+1):
            q+=(1 if i==j else 2)*inv(fft(A[i]*A[j].conj())*fft(B[i]*B[j]).conj()).real
    cross_hat=fft(B).conj()
    for chi,t in batches():
        cross=chi.conj()*A[0]
        for i in (1,2):
            cross+=inv(fft(chi.conj()*A[i])*cross_hat[i])
        q+=2*(t.conj()*cross).sum(0).real
    if q.min()<-1.e-10 or abs(q.sum()-1)>1.e-9:raise ArithmeticError('Readout is not a law')
    q=q.clip(min=0);return q/q.sum(),float(bound)


def _dense(g,s,w,S,tau):
    """Independent D²-by-D² generator and exponential for tiny grids."""
    from scipy.linalg import expm
    D=g.M
    dig=np.array(np.unravel_index(np.arange(D),(g.B,)*g.d)).T
    F=np.exp(2j*np.pi*(dig@dig.T)/g.B)/np.sqrt(D)
    v=F@s;u=F@w;V=F@S
    m=np.outer(v,v.conj()).ravel();z=np.outer(u,v.conj()).ravel()
    K=np.outer(z,m.conj())-np.outer(m,z.conj())
    sectors=((dig[:,None]-dig[None])%g.B)@(g.B**np.arange(g.d-1,-1,-1))
    K[sectors.ravel()[:,None]==sectors.ravel()[None,:]]=0
    K*=np.sqrt(2)/np.linalg.norm(K)
    M=(expm(tau*K)@np.outer(V,V.conj()).ravel()).reshape(D,D)
    d=S.copy();d[0]+=1.;d/=np.linalg.norm(d)
    T=F.conj().T@M@F@(np.eye(D)-2*np.outer(d,d))
    return np.bincount(sectors.ravel(),weights=abs(T.ravel())**2,minlength=D)


def test():
    from time import perf_counter
    rng=np.random.default_rng(214923)
    errs=[];ratios=[];count=0
    def unit(a):return a/np.linalg.norm(a)
    def H(q,p):return np.linalg.norm(np.sqrt(q)-np.sqrt(p))/np.sqrt(2)
    for g in [Grid(1,2),Grid(2,1),Grid(3,1),Grid(2,2)]:
        for j in range(6):
            s=unit(rng.random(g.M)**2);w=rng.normal(size=g.M)
            S=s.copy() if j%2 else unit(rng.random(g.M))
            tau=[-.1,.25,1.,-2.,.03,2.5][j]
            ref=_dense(g,s,w,S,tau)
            q,err=law(g,s,w,S,tau)
            errs.append(max(abs(ref-q)));assert err==0
            for r in sorted(set([0,1,2,g.M//2,g.M-1])):
                q,b=law(g,s,w,S,tau,r);h=H(q,ref)
                assert h<=b+1.e-10 and b<=2*abs(tau)/(r+1)+1.e-10
                count+=1
                if b>1.e-11:ratios.append(h/b)
    print(len(errs),'dense full comparisons, maximum cell error',max(errs))
    print(count,'sector-cut bounds checked, largest H / bound',max(ratios))
    assert max(errs)<1.e-10
    g=Grid(5,2);D=g.M
    s=unit(rng.random(D)**3);S=unit(.8*s+.2*unit(rng.random(D)))
    w=unit(rng.random(D));tau=.25
    start=perf_counter();ref,_=law(g,s,w,S,tau)
    print('D',D,'full law seconds',round(perf_counter()-start,6))
    for r in [0,1,4,16,64]:
        start=perf_counter();q,b=law(g,s,w,S,tau,r)
        print('retained',r,'H',H(q,ref),'bound',b,'seconds',round(perf_counter()-start,6))
        assert H(q,ref)<=b+1.e-10
    for s in (np.ones(D)/np.sqrt(D),np.eye(1,D).ravel()):
        S=unit(rng.random(D));q,b=law(g,s,s,S,.25,8)
        assert b==0 and max(abs(q-S*S))<1.e-12
        q,b=law(g,s,w,S,.25,8)
        assert abs(q.sum()-1.)<1.e-10
    print('Zero-gradient and singular spectral inputs passed.')


if __name__=='__main__':test()
