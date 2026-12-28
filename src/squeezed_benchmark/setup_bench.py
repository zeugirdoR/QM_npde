"""One signal port, one draw per use. All attenuation follows the displacement."""
from math import sqrt, log, exp, pi
import numpy as np
from four import eta,E,ell,g,p0,Q
r=.5*log(19.)
z=(sqrt(E+1)-sqrt(E))**2
vB=(1/19+ell)/2
vI=(z+ell)/4
sI=eta*vI
sB=eta*vB
ref=5.
def settings():
    a=.006
    A=sqrt(eta)*np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    offset=np.array([.011,-.014])
    assert np.linalg.norm(A-np.eye(2),2)<1-g
    return r,eta,sB,A,offset
def quantum_genie():
    a=eta*np.cosh(2*r)+1-eta
    b=eta*np.sinh(2*r)
    Vq=np.array([[a,b],[b,a]])/4
    Vp=np.array([[a+4*eta,-b],[-b,a]])/4
    D=Vq-np.linalg.inv(Vp)/16
    u=(D[0,0]-D[0,1]**2/D[1,1])/eta
    check=D-np.diag([eta*u,0])
    assert np.linalg.eigvalsh(check).min()>-1e-11
    return a,b,u
if __name__=='__main__':
    print('E eta ell r z vB vI sB sI vB/vI',E,eta,ell,r,z,vB,vI,sB,sI,vB/vI)
    print('source squeezing in dB',10*log(19,10),-10*log(z,10))
    a,b,u=quantum_genie()
    print('EPR covariance a,b and effective scalar noise u',a,b,u)
    print('log N times risk / G0, lower EPR, upper independent',8.5*u/(1+u),8.75*sI/(g*g))
