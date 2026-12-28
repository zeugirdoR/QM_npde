"""Same density observable, physical phase input and a central receiver.
The measurement benchmark uses a single simultaneous exposure. Compare
coherent optical probes with a mean of two incident signal photons.
"""
from math import pi,sin,cos,exp,sqrt
import numpy as np
from verify import bell,X,Z,base,scale,kernel
rng=np.random.default_rng(228947)
w=pi/24
M=.5+sin(4*w)/(8*w)
def bound(eta):
    # Relative squared overlap of any two fixed-amplitude coherent outputs.
    return M*exp(-8*eta*sin(pi/8)**2)
def risks(eta,V,availability=1.):
    return (M-availability*eta**2*V**2*M**2,bound(eta),M*(1-eta/2)**2)
def matrix_test():
    psi=bell()
    errors=[]
    J=np.kron(X,X)
    for alpha in np.linspace(-2*pi,2*pi,2049):
        u=np.diag(np.exp(-.5j*alpha*np.diag(Z)))
        pair=np.kron(u,u)@psi
        parity=np.vdot(pair,J@pair).real
        errors.append([abs(parity-cos(2*alpha)),abs(kernel(alpha,-alpha)-base-scale*parity)])
    print('Maximum phase-parity and density errors',np.max(errors,axis=0))
    assert np.max(errors)<2.e-14
def experiment(eta,V,birth=1,n=400000):
    theta=rng.uniform(-w,w,n)+(pi/2)*rng.integers(0,2,n)
    c=np.cos(2*theta)
    # A sign for every trial with a registered pair. Zero for all other trials.
    sign=np.where(rng.random(n)<(1+V*c)/2,1.,-1.)
    pair=(rng.random(n)<birth)&(rng.random(n)<eta)&(rng.random(n)<eta)
    estimate=V*M*sign*pair
    mse=np.mean((estimate-c)**2)
    theory,coh,sep=risks(eta,V,birth)
    assert abs(mse-theory)<.004
    # Even if the receiver knows the nuisance angle, the pair of pure
    # coherent outputs has overlap exp[-4 eta sin^2(pi/8)]. The binary
    # optimal basis below saturates the lower bound for the known offset.
    ov=exp(-4*eta*sin(pi/8)**2)
    pure=np.array([[sqrt((1+ov)/2),sqrt((1-ov)/2)],
                   [sqrt((1+ov)/2),-sqrt((1-ov)/2)]])
    meas=np.array([[1,1],[1,-1]])/sqrt(2)
    probs=(pure@meas.T)**2
    soft=(probs[0]-probs[1])/probs.sum(axis=0)
    genie_risk=M*.5*np.sum(probs*(np.array([[1.],[-1.]])-soft)**2)
    assert abs(genie_risk-coh)<1.e-14
    print('%.2f %.2f %.2f  %.7f %.7f %.7f %.7f  %d / %d'%(eta,V,birth,theory,mse,coh,sep,n-pair.sum(),n))
if __name__=='__main__':
    matrix_test()
    print('M2, density offset, density scale',M,base,scale)
    print('eta V birth     QM theory  simulation coherent-lower product-lower   midpoint/all')
    for eta,V,birth in [(1,1,1),(.95,.98,1),(.9,.95,1),(.9,.95,.95),(.85,.95,1),(.8,.9,1)]:
        experiment(eta,V,birth)
    for eta,V in [(1.,1.),(.9,.95)]:
        q,c,s=risks(eta,V)
        print('eta V min birth for a certified gap vs coherent / two independent photons',
              eta,V,(M-c)/(eta**2*V**2*M**2),(M-s)/(eta**2*V**2*M**2))
