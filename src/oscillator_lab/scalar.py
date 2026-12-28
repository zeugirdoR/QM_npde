"""Independent test of the random-projection channel and risk integral.
This checks the estimator with fitted controls to validate the
spherical harmonic algebra. The bound in risk.py includes noisy controls.
"""
from apparatus import *
def test():
    rng=np.random.default_rng(5214)
    # Check at the proposed size by accumulating the scalar score at
    # three frequencies and several angular degrees, in bounded memory.
    N=10**7; n,m0,mg=sizes(N)
    params=make_setup()
    r,eta,s,A,b=params
    H,mu,V,pp,counts=pilot(rng,N,params)
    k,lo=lower(N)
    amp=sqrt(17/(1+k*k))
    K,D=design(N,s/.9,True)
    freq=np.array([1.,4.,k])
    angular=np.array([0,1,2,3,7])
    Z=np.zeros((len(freq),len(angular)),complex)
    second=np.zeros(Z.shape)
    missed=0
    for start in range(0,n,100000):
        size=min(100000,n-start)
        x=rng.normal(size=(size,2))
        mag=abs(x[:,0])
        x[:,0]=np.where(rng.random(size)<.5*(1+amp*np.sin(k*mag)),mag,-mag)
        f=rng.random(size)<p0
        missed+=size-int(f.sum())
        theta=rng.uniform(0.,2*pi,size)
        u=np.column_stack((np.cos(theta),np.sin(theta)))
        # Project directly onto H.T u. No orthogonal science number is needed.
        direction=u@H
        z=np.sum(direction*(x@A.T+b-mu),axis=1)+rng.normal(size=size)*np.sqrt(s*np.sum(direction**2,axis=1))
        vh=np.sum((direction@V)*direction,axis=1)
        basis=np.cos(theta[:,None]*angular[None,:])
        basis[:,1:]*=sqrt(2)
        for ix,rad in enumerate(freq):
            val=f*np.exp(vh*rad**2/2)/pp
            for odd in [0,1]:
                idx=angular%2==odd
                score=(1j*np.sin(rad*z) if odd else np.cos(rad*z))*val
                Z[ix,idx]+=score@basis[:,idx]
                second[ix,idx]+=(abs(score)**2)@(basis[:,idx]**2)
    Z/=n
    se=np.sqrt(np.maximum(0,second/n-abs(Z)**2)/n)
    # Exact conditional angular moments given fitted pilots, by numerical
    # integration on a fine circular grid. Gaussian noise averaged analytically.
    theta=np.arange(4096)*2*pi/4096
    u=np.column_stack((np.cos(theta),np.sin(theta)))
    harm=np.cos(theta[:,None]*angular[None,:]);harm[:,1:]*=sqrt(2)
    predictions=[]
    for rad in freq:
        t=rad*u@H
        conditional=(p0/pp)*truth(t@A,k,amp)*np.exp(1j*(t@(b-mu))+.5*np.sum((t@(V-s*np.eye(2)))*t,axis=1))
        predictions.append(conditional@harm/len(u))
    zmax=np.max(abs(Z-np.array(predictions))/se)
    print('Scalar calibration counts',counts)
    print('Scheduled science, missed science, scheduled total',n,missed,n+m0+mg)
    print('K, D, maximum active degree',K,D,int(K*D/2))
    print('15 scalar coefficients, largest deviation in empirical standard errors',zmax)
    assert zmax<6
    # Independent check on angular weight bounds.
    rtest=np.linspace(.01,K-.01,1000)
    ell=np.arange(1,int(K*D/2)+1)
    W=maxweights(rtest[:,None],K,D)
    even=(1-rtest/K)**2+2*W[:,1::2].sum(axis=1)
    odd=2*W[:,::2].sum(axis=1)
    angle=rng.uniform(0,2*pi,len(W))
    val=even*np.cos(angle)**2+odd*np.sin(angle)**2
    assert np.max(val-np.maximum(even,odd))<=1e-12
    for J in [0,4096,8192,16384]:
        print('Risk check quadrature cells',J,upper(N,s/.9,K,D,J))
if __name__=='__main__':test()
