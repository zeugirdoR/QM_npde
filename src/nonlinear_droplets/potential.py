"""Check the fixed, data-independent nonlinear penalty and its proximal map."""
from numpy.polynomial.legendre import leggauss
import numpy as np
import filter

def apply(x,R):
    return x*filter.gain(x*x,R)

def penalty_on_image(t,R):
    # t is the input radius, y=f(t). f is a polynomial of degree 2R-1.
    # Integrate f rather than numerically invert it inside the integral.
    u,w=leggauss(R)
    y=apply(t,R)
    twice_int=t*(apply(t[:,None]*((u+1.)*.5),R)@w)
    return 2*t*y-twice_int-y*y

def check():
    t=np.linspace(0.,1.,1025)
    for R in (2,4,8,16,32,64,128,256):
        y=apply(t,R)
        assert y[0]==0 and y[-1]==1 and np.all(np.diff(y)>0)
        penalty=penalty_on_image(t,R)
        assert min(penalty)>-1.e-12 and min(np.diff(penalty))>-1.e-12
        # Score all 1,025 candidate radii per input. The refined grid contains the optimizer.
        L=(y[None,:]-t[:,None])**2+penalty
        error=np.max(np.diag(L)-L.min(axis=1))
        assert error<1.e-11
        if R==2:
            assert np.max(abs(penalty-1.5*y**(4/3)+y*y))<1.e-12
        print('R',R,'max loss above grid minimum',float(error),'penalty(1)',float(penalty[-1]))
    print('PASS. 8200 scalar minimizers tested with 1025 candidates each.')
if __name__=='__main__':check()
