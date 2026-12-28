"""Independent small-state, sampling and density checks.  All times are dimensionless."""
import numpy as np
from scipy.linalg import expm
from scipy.integrate import quad
from numpy import kron, pi

X = np.array([[0,1],[1,0]],complex)
Y = np.array([[0,-1j],[1j,0]])
Z = np.diag([1.,-1.])
I = np.eye(2)
XX = kron(X,X)
G = (kron(Z,I)+kron(I,Z))/2
initial = np.eye(4)[:,1]
pair = kron(np.diag([1,1j]),X) @ expm(-1j*pi*(XX+kron(Y,Y))/8) @ initial
target = np.array([1,0,0,1])/np.sqrt(2)
assert np.linalg.norm(pair-target) < 1e-12
print('Exchange state error',np.linalg.norm(pair-target))
def measured(a):
    return kron(X,X*np.cos(2*a)+Y*np.sin(2*a))
def rho(u):
    return np.outer(u,u.conj())
def mean(R,O):
    return np.trace(R@O).real
def shift(t):
    return np.diag(np.exp(-1j*t*np.diag(Z)/2))
def parity(x,y,a):
    state = kron(shift(x),shift(y))@pair
    return mean(rho(state),measured(a))
R = .76
w = lambda x: 105/(32*pi*R**3)*max(0,1-(x/R)**2)**2
integral = quad(lambda x: 4*pi*x*x*w(x),0,R)[0]
assert abs(integral-1)<1e-12
print('Spatial mode normalization',integral)
# Transfer from two excited internal modes to two one-photon output modes.
K = np.block([[np.zeros((2,2)),I],[I,np.zeros((2,2))]])
T = expm(-1j*pi/2*K)[2:,:2]
assert np.linalg.norm(kron(T,T)@pair+target)<1e-12
print('Transfer error (global minus sign removed)',np.linalg.norm(kron(T,T)@pair+target))
# Coherent three-level source with the specified eigenphases.
p = np.array([.23,.32,.45])
phi = np.array([-.42,.31,2.18])
source = np.sqrt(p)*np.exp(1j*np.array([.7,-.1,1.1]))
U = expm(-1j*kron(G,np.diag(phi)))
out = U@kron(rho(pair),rho(source))@U.conj().T
red = np.trace(out.reshape(4,3,4,3),axis1=1,axis2=3)
bath = np.trace(out.reshape(4,3,4,3),axis1=0,axis2=2)
diff = phi[:,None]-phi[None,:]
assert np.allclose(bath,rho(source)*np.cos(diff))
chi = p@np.exp(2j*phi)
print('QND source characteristic function',chi)
assert abs(2*red[3,0]-chi)<1e-12
assert abs(mean(np.diag(np.diag(red)),XX))<1e-12
err,err2,err3 = [],[],[]
# Compare independent physical matrices, elliptical compact mixture and harmonic.
s = np.arctanh(.25)
h = 1.17
C = 3/(pi*h*h)
for a in np.linspace(0,pi,17):
    O = measured(a)
    err.append(abs(mean(red,O)-np.real(chi*np.exp(-2j*a))))
    common = sum(p[i]*parity(t,t,a) for i,t in enumerate(phi))
    indep = sum(p[i]*p[j]*parity(t,u,a) for i,t in enumerate(phi) for j,u in enumerate(phi))
    alt = np.real((p@np.exp(1j*phi))**2*np.exp(-2j*a))
    err2 += [abs(indep-alt),abs(mean(red,O)-common)]
    if a==0:
        print('Shared phase vs independent phases at angle zero',common,indep)
    z = h*np.array([np.cos(a),np.sin(a)])/np.sqrt(2*np.cosh(s))
    for t in np.linspace(-pi,pi,43):
        k = []
        for b in [2*t+pi/4,2*t-pi/4]:
            M = expm(-s*(Z*np.cos(b)+X.real*np.sin(b)))
            assert abs(np.linalg.det(M)-1)<1e-12
            k.append(C*max(0,1-z@M@z/h**2)**2)
        err3.append(abs(np.mean(k)-C*(33/128+np.sqrt(2)/16*parity(t,t,a))))
        # Two encounters by the same unentangled probe.
        v = shift(t)@shift(t)@(np.ones(2)/np.sqrt(2))
        err2.append(abs(mean(rho(v),np.cos(2*a)*X+np.sin(2*a)*Y)-parity(t,t,a)))
print('Max errors for source trace, common/independent/two-pass checks, compact density',max(err),max(err2),max(err3))
assert max(err+err2+err3)<2e-12
# A genuinely continuous, unknown-to-the-receiver experiment. Inverse CDF using
# monotone bisection for (1+2m cos(2phi))/(4pi); no outcomes are rejected.
rng=np.random.default_rng(4171)
n=100000
ns,nc=88360,11640
m=.09
u=4*pi*rng.random(ns)
lo,hi=np.zeros(ns),np.full(ns,4*pi)
for _ in range(52):
    mid=(lo+hi)/2
    below=mid+m*np.sin(2*mid)<u
    lo=np.where(below,mid,lo)
    hi=np.where(below,hi,mid)
phase=np.r_[mid,np.zeros(nc)]
survive = (rng.random(n)<.99)&(rng.random(n)<.98)&(rng.random(n)<.98)
scores=survive*np.where(rng.random(n)<(1+.99*np.cos(2*phase))/2,1,-1)
assert scores.shape==(n,)
est=scores[:ns].mean()/max(.94,scores[ns:].mean())
print('All-attempt counts (-,0,+) at m=0.09 for sensing and controls')
for data in [scores[:ns],scores[ns:]]:
    print(np.bincount(data+1,minlength=3))
print('Estimate from this one data set',est)
assert abs(est-m) < .025
# A general multivariate extension when the apparatus supports programmable
# projections. Product quadrature over independent positive and negative
# frequency draws verifies the separable kernel without a sampling approximation.
from numpy.polynomial.legendre import leggauss
nodes,weights=leggauss(28)
freq_width=1.3
nodes=nodes*freq_width
weights=weights/2
delta=nodes[:,None]-nodes[None,:]
pw=weights[:,None]*weights[None,:]
x=np.array([[.65,.14,-.7],[-.3,.4,.12],[.7,.8,.4]])
query=np.array([.27,.06,.07])
# Independent pairs per coordinate give a product of complex expectations.
averaged=np.array([np.prod([np.sum(pw*np.exp(1j*delta*dx)) for dx in v-query]) for v in x])
analytic=np.prod(np.sinc(freq_width*(x-query)/pi)**2,axis=1)
scale=(freq_width/pi)**3
assert np.max(abs(averaged-analytic))<1e-12
print('3-D smoothed density, projection quadrature and direct kernel',scale*(p@averaged).real,scale*(p@analytic))
# Separate random projections, with each physical phase run through the two qubits.
err4=[]
for _ in range(50):
    v=x[rng.choice(3,p=p)]
    t=np.diff(rng.uniform(-freq_width,freq_width,(2,3)),axis=0)[0]
    err4.append(abs(parity(t@v/2,t@v/2,t@query/2)-np.cos(t@(v-query))))
assert max(err4)<1e-12
print('Largest matrix error over 50 projected phases',max(err4))
