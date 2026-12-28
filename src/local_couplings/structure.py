"""Check dense statistical coupling and a regime in which clipping actually occurs."""
import numpy as np
import local
from roots import Grid
rng=np.random.default_rng(12345)
# Finite differences of the gradient after eliminating the observation.
F=np.sqrt(rng.dirichlet(np.ones(12),size=5));z=np.arange(1.,6.)/5
w=z@F;L=np.linalg.norm(w);e=w/L
H=4*np.eye(5)-8*local.BETA/L*(F@(np.eye(12)-np.outer(e,e))@F.T)
def grad(y):
    v=y@F
    return 4*(y-1)+8*local.BETA*(1-F@(v/np.linalg.norm(v)))
step=1.e-5
test=np.array([(grad(z+step*d)-grad(z-step*d))/(2*step) for d in np.eye(5)])
err=np.max(abs(H-test))
print('Hessian maximum error',err,'nonzero off-diagonal upper entries',np.sum(abs(np.triu(H,1))>1.e-10))
assert err<1.e-8 and np.max(abs(H@z-4*z))<1.e-11
# Three diffuse models and a single distant point model.
# This diagnostic changes beta and does not enter the statistical study.
g=Grid(2,2);x=np.arange(16)
F=np.vstack([np.sqrt((1+a*np.cos(2*np.pi*x/16))/16) for a in (.4,.5,.6)]+[np.eye(16)[0]])
old=local.BETA
try:
    local.BETA=1.5
    seq=local.init(g);psi=local.forward(g,seq)
    A,z=local.action(F,local.root(psi))
    print('Clipping example, initial action and weights',A,z)
    assert z[3]==0. and min(z[:3])>0.
    for _ in range(8):
        psi,val=local.sweep(g,F,seq,psi)
        assert val<=A+1.e-10;A=val
    A,z=local.action(F,local.root(psi))
    print('Final action and weights after eight sweeps',A,z)
    assert z[3]==0. and min(z[:3])>0.
finally:
    local.BETA=old
