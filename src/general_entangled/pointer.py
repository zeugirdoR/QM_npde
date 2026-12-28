"""Verify the Fourier-entangled return experiment and the central classical comparator."""
import numpy as np
from math import pi,lgamma,log,ceil
from droplet import Droplet
rng=np.random.default_rng(2721)

def prep(M,L):
    window=(np.arange(L)<M)/np.sqrt(M)
    return window,np.fft.fft(window,norm='ortho')
def full_tensor(steps,M):
    # QFT convention: F_kl=exp(-2 pi i k l / L)/sqrt(L).
    d=len(steps)
    L=1<<((d+1)*M-1).bit_length()
    window,fw=prep(M,L)
    psi=np.zeros((L,)*d,complex)
    psi[(slice(None),)+(0,)*(d-1)]=fw
    # Modular controlled additions fan out each frequency label.
    for k in range(L):
        for j in range(1,d):
            psi[k]=np.roll(psi[k],k,axis=j-1)
    # Schmidt rank across a single register vs all the others.
    sv=np.linalg.svd(psi.reshape(L,-1),compute_uv=False)
    rank=np.count_nonzero(sv>1.e-10)
    assert rank>1
    for j,a in enumerate(steps):
        dims=[1]*d
        dims[j]=L
        psi*=np.exp(-2j*pi*np.arange(L)*a/L).reshape(dims)
    for k in range(L):
        for j in reversed(range(1,d)):
            psi[k]=np.roll(psi[k],-k,axis=j-1)
    state=np.fft.ifft(psi[(slice(None),)+(0,)*(d-1)],norm='ortho')
    assert np.linalg.norm(state-np.roll(window,sum(steps)))<1.e-12
    # H on the low log2(M) bits implemented blockwise.
    H=np.eye(1)
    while H.shape[0]<M: H=np.kron(H,np.array([[1.,1.],[1.,-1.]])/np.sqrt(2))
    out=(state.reshape(-1,M)@H).ravel()
    assert abs(np.vdot(out,out).real-1)<1.e-12
    return L,rank,abs(out[0])**2,max(0.,1-sum(steps)/M)**2

def compressed(steps,M):
    # d correlated frequencies have only L populated basis vectors.
    d=len(steps)
    L=1<<((d+1)*M-1).bit_length()
    window,fw=prep(M,L)
    for s in steps:
        fw*=np.exp((-2j*pi/L)*((np.arange(L)*int(s))%L))
    out=np.fft.ifft(fw,norm='ortho')
    return abs(np.vdot(window,out))**2

def run():
    print('Explicit tensor dimensions, Schmidt rank, return, expected')
    for steps,M in [([1,2],8),([4,0],4),([4,4],4),([1,1,0],4),([1,0,0,0],2),([2,2,2,2],2)]:
        L,rank,z,t=full_tensor(steps,M)
        print(len(steps),L,rank,'%.9g %.9g'%(z,t))
        assert abs(z-t)<1.e-12
    print('Dimension, fractional bits, qubits per mode, mode qubits, compressed probability, disagreement')
    for d,b in [(2,8),(4,8),(8,8),(16,8),(32,8),(64,8),(128,8)]:
        M=1<<b
        steps=rng.multinomial(97,np.full(d,1/d))
        z=compressed(steps,M)
        t=(1-97/M)**2
        q=b+d.bit_length()
        print('%3d %2d %2d %4d %.10f %.3g'%(d,b,q,d*q,z,abs(z-t)))
        assert abs(z-t)<1.e-11
    print('Heterogeneous covariance and weights, exact KDE checks')
    for d in [1,2,5,11]:
        n=31
        X=rng.normal(size=(n,d))*.33
        x=rng.normal(size=d)*.12
        W=rng.uniform(0.,1.,n)
        B=rng.normal(size=(n,d,d))*.22
        S=B@B.swapaxes(1,2)+np.eye(d)*1.4
        model=Droplet(X,S,W)
        C=np.exp(lgamma(d/2+3)-log(2)-d/2*log(pi))
        ref=sum(W[i]*C*max(0,1-(x-X[i])@np.linalg.inv(S[i])@(x-X[i]))**2/np.sqrt(np.linalg.det(S[i])) for i in range(n))/W.sum()
        print(d,model.pdf(x),ref,abs(model.pdf(x)-ref))
        assert np.isclose(model.pdf(x),ref,rtol=1.e-12,atol=1.e-14)
    print('Synthetic two-component data, common correlated shape, query at origin')
    print('d b    a    |digital-a|  direct var  binary var   binary/direct   loss90/direct')
    for d in [2,4,8,16,32,64]:
        n=8192
        R=.4**np.abs(np.subtract.outer(np.arange(d),np.arange(d)))
        L=np.linalg.cholesky(R)
        X=rng.normal(size=(n,d))@L.T
        X[:,0]+=rng.choice([-1,1],n)*.85
        h=np.sqrt(d)*1.1
        model=Droplet(X,h*h*R)
        x=np.zeros(d)
        scores=model.scores(x)
        a=scores.mean()
        var=scores.var()
        b=12
        ap=model.mean(x,b)
        assert np.max(abs(model.scores(x,b)-scores))<=d/2**b+1.e-14
        print('%2d %d %.7g %.4g %.6g %.6g %.4f %.4f'%(d,b,a,abs(ap-a),var,a*(1-a),a*(1-a)/var,a*(1/.90-a)/var))
        if d==8:
            print('Readout d8, 100000 scheduled estimates',model.return_measurement(x,100000,.9,b,seed=311))
    print('Ideal trial count for 10 pct relative RMS at a fixed radius, X normal, query 0, h=2')
    from scipy.special import gammainc
    for d in [2,4,8,16,24,32,64]:
        h=2.
        a=gammainc(d/2,h*h/2)-2*d/h**2*gammainc((d+2)/2,h*h/2)+d*(d+2)/h**4*gammainc((d+4)/2,h*h/2)
        print('%2d %.7g %.7g'%(d,a,ceil((1-a)/a*100)))
    print('Exact d=1 quadrature and d=2 numerical mass of the normalized continuous mixture')
    from scipy.integrate import quad
    f=Droplet(np.array([[-.1],[.4]]),np.array([[[.5]],[[.9]]]),weights=[2,3])
    mass=quad(lambda x:f.pdf([x]),-2,2,epsabs=1.e-10,points=[-.1-np.sqrt(.5),-.1+np.sqrt(.5),.4-np.sqrt(.9),.4+np.sqrt(.9)])[0]
    g=Droplet(np.array([[-.1,.2],[.4,-.3]]),np.array([[[.6,.1],[.1,.9]],[[.8,-.2],[-.2,.7]]]),weights=[2,3])
    nodes,weights=np.polynomial.legendre.leggauss(175)
    mass2=4*sum(fx*fy*g.pdf([2*x,2*y]) for x,fx in zip(nodes,weights) for y,fy in zip(nodes,weights))
    print(mass,mass2)
    assert abs(mass-1)<1.e-12 and abs(mass2-1)<5.e-6
if __name__=='__main__': run()
