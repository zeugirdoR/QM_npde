"""Real-amplitude simulation of two controlled 4-port registers in 2D.
Each row uses two plane rotations (a third routes outside points).
Data-dependent controls are treated as available, not synthesized here.
"""
import numpy as np
from metric_droplet import constant,density,hessian,metric,pilot_state

def plane(i,j,a):
    U=np.eye(4)
    U[i,i]=U[j,j]=np.cos(a)
    U[i,j]=-np.sin(a)
    U[j,i]=np.sin(a)
    return U

def program(u):
    r=np.linalg.norm(u)
    if r>=1: return plane(0,3,np.pi/2)
    return plane(1,2,np.arctan2(u[1],u[0]))@plane(0,1,np.arcsin(r))

def run():
    rng=np.random.default_rng(37)
    n=64
    X=rng.normal(size=(n,2))@np.array([[.8,.4],[0,.25]])
    z=np.array([.25,-.1])
    b=1.2
    h=.65
    # Row address is retained and orthogonal. psi[i,:] is the i-th block.
    gates=np.array([program(u) for u in (X-z)/b])
    assert np.allclose(gates.transpose(0,2,1)@gates,np.eye(4))
    psi=gates[:,:,0]/np.sqrt(n)
    assert np.allclose(psi*np.sqrt(n),pilot_state(X,z,b))
    p=np.sum(psi**2,axis=0)
    # Rotate (u1,u2) to ((u1+u2)/sqrt(2),(u2-u1)/sqrt(2)).
    q=np.sum((psi@plane(1,2,-np.pi/4).T)**2,axis=0)
    H=4*constant(2)/b**4*np.array([[2*p[1]-p[0],q[1]-q[2]],
                                     [q[1]-q[2],2*p[2]-p[0]]])
    assert np.allclose(H,hessian(X,z,b))
    G=metric(H)
    U=((X-z)@np.linalg.cholesky(G))/h
    # Apply a second identical controlled preparation to a fresh register.
    state=np.array([np.kron(program(u),program(u))[:,0] for u in U])/np.sqrt(n)
    assert np.isclose(np.sum(state**2),1)
    prob=float(state[:,0]@state[:,0])
    out=constant(2)*prob/h**2
    ref=density(X,z,h,G)
    assert np.isclose(out,ref)
    print('64 address states, two 4-port registers, no postselection')
    print('Hessian maximum absolute discrepancy %.3g'%np.max(abs(H-hessian(X,z,b))))
    print('Joint zero probability %.8f, density %.8f, absolute discrepancy %.3g'%(prob,out,abs(out-ref)))
if __name__=='__main__': run()
