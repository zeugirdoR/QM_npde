"""Four-copy spin receiver and all-attempt multivariate risk checks."""
import numpy as np
from math import pi,sqrt
from functools import reduce

a=4/(1+sqrt(6))
C=a*a/2
phases=np.arange(6)*pi/3
# Construct total-spin multiplets directly in the 16 dimensional Hilbert space.
I=np.eye(2)
X=np.array([[0.,1.],[1.,0.]])
Y=np.array([[0.,-1j],[1j,0.]])
Z=np.diag([1.,-1.])
def spin(P):
    return sum(reduce(np.kron,[P if i==j else I for i in range(4)]) for j in range(4))/2
Jx,Jy,Jz=[spin(P) for P in (X,Y,Z)]
J2=Jx@Jx+Jy@Jy+Jz@Jz
Jm=Jx-1j*Jy
povm=[]
reports=[]
for j in [2,1,0]:
    # Basis at highest m for each multiplicity. Fix the lower-m phases
    # by applying J_minus, never by diagonalizing independently.
    ids=np.flatnonzero(np.diag(Jz)==j)
    vals,V=np.linalg.eigh(J2[np.ix_(ids,ids)])
    high=np.eye(16)[:,ids]@V[:,np.isclose(vals,j*(j+1))]
    assert high.shape[1]=={2:1,1:3,0:2}[j]
    layers=[high]
    for m in range(j,-j,-1):
        layers.append(Jm@layers[-1]/sqrt((j+m)*(j-m+1)))
    for angle in phases:
        mat=sum(np.exp(1j*angle*l)*Q for l,Q in enumerate(layers))
        povm.append(mat@mat.conj().T/len(phases))
        reports.append({2:a,1:a/sqrt(3),0:0.}[j]*np.exp(1j*angle))
povm=np.array(povm)
reports=np.array(reports)
assert min(np.linalg.eigvalsh(povm).ravel())>-1e-12
assert np.max(abs(povm.sum(axis=0)-np.eye(16)))<1e-12
def probabilities(z):
    rho=(I+z.real*X+z.imag*Y)/2
    R=reduce(np.kron,[rho]*4)
    vals=np.einsum('kij,ji->k',povm,R).real
    assert vals.min()>-1e-12 and abs(vals.sum()-1)<1e-12
    return np.maximum(vals,0)/vals.sum()
errs=[]
for mag in np.linspace(0,1,17):
    for angle in np.linspace(-pi,pi,19):
        z=mag*np.exp(1j*angle); p=probabilities(z)
        u=mag**2
        sector=p.reshape(3,6).sum(axis=1)
        pred=np.array([5+10*u+u*u,3*(1-u)*(3+u),2*(1-u)**2])/16
        errs.extend([abs(p@reports-z),abs(p@abs(reports)**2-C*(1+u)),max(abs(sector-pred))])
assert max(errs)<1e-12
print('323 complex Bloch vectors, maximum POVM moment or sector error',max(errs))
print('Four-copy worst complex risk constant',4*C)
# Haar convention on the two-torus. W excludes the known zero coefficient.
k=np.array([[1,0],[0,1],[1,1],[1,-1]])
w=2.**(-np.sum(abs(k),axis=1))
W=w.sum()
p=w/W
M=len(w)
n=100000000
nc=2000000
B=(n-nc)//4
L=.99
h=.008
assert nc>=B*(1-L**2)/((1-C)*L**2)
assert 2*sqrt(2)*M*h<1
def bounds(n,nc,L,h):
    B=(n-nc)//4
    assert n==4*B+nc
    assert nc>=B*(1-L**2)/((1-C)*L**2)
    H=1/((B+1)*p)+3/((B+1)*(B+2)*p*p)
    q=2*np.sum(w*w*(C/L**2*H+np.exp(B*np.log1p(-p))))
    def lower(F):
        return 8*W**2/(n*F/(1-2*sqrt(2)*h)+2*M*pi**2/h**2)
    return q,lower(4/3),lower(1.)
Q,A,S=bounds(n,nc,L,h)
print('Upper, coherent lower, separable lower',Q,A,S)
print('Certified reductions',1-Q/A,1-Q/S)
assert Q<A<S
print('Ten times smaller budget',bounds(n//10,nc//10,L,h))
assert bounds(n//10,nc//10,L,h)[0]>bounds(n//10,nc//10,L,h)[1]
# Direct check of the torus convolution for an asymmetric correlated law.
locations=np.array([[.31,.73],[-.77,1.84],[1.52,-1.37]])
mass=np.array([.41,.21,.38])
chi=mass@np.exp(1j*locations@k.T)
y=np.random.default_rng(3845).uniform(-pi,pi,(100,2))
direct=np.prod(1+np.cos(y[:,None,:]-locations[None,:,:]),axis=2)@mass
via=1+2*(np.exp(-1j*y@k.T)@(w*chi)).real
assert max(abs(direct-via))<1e-12
print('Density reconstruction error',max(abs(direct-via)))
# Simulate all n scheduled windows by sampling the exact block counts.
# Singlets and empty bins contribute zeros. Controls are calibrated each run.
rng=np.random.default_rng(26013)
def simulate(true,rep,gain=.993):
    count=rng.multinomial(B,p,size=rep)
    assert np.all(4*count.sum(axis=1)+nc==n)
    D=np.maximum(L,2*rng.binomial(nc,(1+gain)/2,size=rep)/nc-1.)
    estimate=np.zeros_like(count,dtype=complex)
    zero=np.zeros(rep,dtype=int)
    for j in range(M):
        prob=probabilities(gain*true[j])
        # NumPy multinomial with vector sample sizes is equivalent to repeated draws.
        samples=rng.multinomial(count[:,j],prob)
        assert np.all(samples.sum(axis=1)==count[:,j])
        zero+=samples[:,12:].sum(axis=1)
        estimate[:,j]=samples@reports/np.maximum(count[:,j],1)/D
    loss=2*np.sum(abs((estimate-true)*w)**2,axis=1)
    print('Mean MISE, MC standard error, j=0 fraction',loss.mean(),loss.std(ddof=1)/sqrt(rep),zero.mean()/B)
    assert loss.mean()<Q+6*loss.std()/sqrt(rep)
for v in [np.zeros(M,dtype=complex),chi]:
    simulate(v,25000)
