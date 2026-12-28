"""Classical normalized vacuum-plus-pairs tangent with a uniform final Y rotation.

Use gram(n, angles, x) for the Gram matrix of the sign characters. Pulse angles
index lexicographic pairs. This is exact for the normalized tangent state and
first order for a full chronological sweep of exp(-i a_ij Y_i X_j) on vacuum.
No state vector is constructed in gram. Run this file for dense reference tests.
"""
from functools import lru_cache
from operator import index
import numpy as np


@lru_cache(16)
def _plan(n):
    # Every triple has a unique representation i<j<k, every quadruple i<j<k<l.
    i,j=np.triu_indices(n,1)
    p=np.zeros((n,n),dtype=np.int32)
    p[i,j]=p[j,i]=np.arange(len(i),dtype=np.int32)
    ij,k=np.nonzero(j[:,None]<np.arange(n)[None,:])
    u,v=i[ij],j[ij]
    triples=(u,v,k,ij,p[u,k],p[v,k])
    ab,cd=np.nonzero(j[:,None]<i[None,:])
    ab=ab.astype(np.int32);cd=cd.astype(np.int32)
    return i,j,p,triples,ab,cd


def gram(n,angles,x):
    """Return E[t t^T] for t=(1, all singles, all lexicographic pairs).

    The normalized pre-rotation state is |empty> + sum_e angles[e] |e>,
    divided by sqrt(1 + ||angles||^2). The subsequent local Y rotation has
    angle arcsin(x). Angles have shape (..., n*(n-1)//2), with leading axes
    preserved. x can be scalar or can broadcast to the leading shape.
    """
    n=index(n)
    if n<1:raise ValueError('Expected a positive integer site count')
    a=np.asarray(angles,dtype=float)
    e=n*(n-1)//2
    if a.ndim<1 or a.shape[-1]!=e or not np.isfinite(a).all():
        raise ValueError('One finite angle per lexicographically ordered pair is required')
    lead=a.shape[:-1];B=int(np.prod(lead,dtype=int));K=1+n+e
    x=np.broadcast_to(np.asarray(x,dtype=float),lead).reshape(B,1)
    if not np.all(abs(x)<=1):raise ValueError('Require -1 <= x <= 1')
    a=a.reshape(B,e);i,j,p,triples,ab,cd=_plan(n)
    A=np.zeros((B,n,n))
    A[:,i,j]=A[:,j,i]=a
    C=A@A
    r=1./(1.+np.einsum('bi,bi->b',a,a)[:,None])
    y=1.-x*x
    # For an X string S, the local readout operator is x Z + sqrt(y) X.
    # Equal basis labels contribute a diagonal sign on incident vertices.
    d=-2.*np.diagonal(C,axis1=1,axis2=2)*r
    h=(4*x*x*a*a+2*y*(a+C[:,i,j]))*r
    m1=x*(1.+d)
    m2=x*x*(1.+d[:,i]+d[:,j])+h
    G=np.empty((B,K,K))
    G[:,0,0]=1.
    G[:,0,1:n+1]=G[:,1:n+1,0]=m1
    G[:,0,n+1:]=G[:,n+1:,0]=m2
    si=G[:,1:n+1,1:n+1]
    sites=np.arange(n);edges=np.arange(e)
    si[:,sites,sites]=1.
    si[:,i,j]=si[:,j,i]=m2
    se=G[:,1:n+1,n+1:];ee=G[:,n+1:,n+1:]
    se[:,i,edges]=m1[:,j];se[:,j,edges]=m1[:,i]
    ee[:,edges,edges]=1.
    b,c,f,bc,bf,cf=triples
    # Shared endpoints cancel in the product of two pair characters.
    ee[:,bc,bf]=ee[:,bf,bc]=m2[:,cf]
    ee[:,bc,cf]=ee[:,cf,bc]=m2[:,bf]
    ee[:,bf,cf]=ee[:,cf,bf]=m2[:,bc]
    t=a[:,bc]*(a[:,bf]+a[:,cf])+a[:,bf]*a[:,cf]
    m3=x*(m2[:,bc]+x*x*d[:,f]+h[:,bf]+h[:,cf]-4.*y*r*t)
    se[:,b,cf]=se[:,c,bf]=se[:,f,bc]=m3
    G[:,n+1:,1:n+1]=se.swapaxes(1,2)
    # Disjoint pairs have three partitions. Products of overlapping edges
    # enter with a negative correction when their shared vertex lies in S.
    step=max(1,(1<<17)//max(1,B))
    for lo in range(0,len(ab),step):
        u=ab[lo:lo+step];v=cd[lo:lo+step]
        b,c,f,g=i[u],j[u],i[v],j[v]
        w=p[b,f];z=p[c,g];o=p[b,g];l=p[c,f]
        p1=a[:,u]+a[:,v];p2=a[:,w]+a[:,z];p3=a[:,o]+a[:,l]
        t=p1*(p2+p3)+p2*p3
        pair=a[:,u]*a[:,v]+a[:,w]*a[:,z]+a[:,o]*a[:,l]
        m4=x*x*(m2[:,u]+m2[:,v]-x*x+h[:,w]+h[:,z]+h[:,o]+h[:,l]-4.*y*r*t)+2.*y*y*r*pair
        ee[:,u,v]=ee[:,v,u]=ee[:,w,z]=ee[:,z,w]=ee[:,o,l]=ee[:,l,o]=m4
    return G.reshape(lead+(K,K))


def _dense(n,a,x,full=False):
    # Independent reference restricted to small widths.
    i,j=np.triu_indices(n,1);e=(1<<i)+(1<<j);bits=np.arange(1<<n)
    psi=np.zeros(1<<n);psi[0]=1.
    if full:
        for b,c,t in zip(i,j,a):
            psi=np.cos(t)*psi+np.sin(t)*(2*((bits>>b)&1)-1)*psi[bits^((1<<b)+(1<<c))]
    else:
        psi[e]=a;psi/=np.linalg.norm(psi)
    theta=.5*np.arcsin(x);s=np.sin(theta);c=np.cos(theta)
    for b in range(n):
        v=psi.reshape(-1,2,1<<b)
        u,w=v[:,0].copy(),v[:,1].copy()
        v[:,0]=((c+s)*u+(c-s)*w)/np.sqrt(2.)
        v[:,1]=((c-s)*u-(c+s)*w)/np.sqrt(2.)
    moments=psi**2
    for b in range(n):
        v=moments.reshape(-1,2,1<<b)
        u,w=v[:,0].copy(),v[:,1].copy()
        v[:,0]=u+w;v[:,1]=u-w
    ids=np.r_[0,1<<np.arange(n),e]
    return moments[ids[:,None]^ids]


def verify():
    rng=np.random.default_rng(2495601)
    worst=0.;derivative=0.;checks=0
    for n in (1,2,3,4,5,6,8,10,12,14):
        e=n*(n-1)//2
        angles=rng.standard_normal((2,4,e))*.45
        angles[1,1]=0.
        xs=np.array([[-1.,-.63,0.,.81],[1.,.08,.379,.99]])
        matrices=gram(n,angles,xs)
        for idx in np.ndindex(xs.shape):
            a,x=angles[idx],xs[idx]
            ref=_dense(n,a,x)
            got=matrices[idx]
            worst=max(worst,float(abs(got-ref).max()))
            np.testing.assert_allclose(got,gram(n,a,float(x)),atol=1.e-13,rtol=0.)
            checks+=1
        if 2<=n<=10:
            a=angles[0,0];a/=np.linalg.norm(a);x=.37;h=1.e-5
            exact=(_dense(n,h*a,x,True)-_dense(n,-h*a,x,True))/(2*h)
            tangent=(gram(n,h*a,x)-gram(n,-h*a,x))/(2*h)
            derivative=max(derivative,float(abs(exact-tangent).max()))
    assert worst<1.e-12 and derivative<1.e-8
    print('Dense tangent state comparisons',checks,'maximum Gram error',worst)
    print('Full signed sweep central derivative comparison, maximum error',derivative)


if __name__=='__main__':verify()
