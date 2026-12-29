# checks: (1) <1^N| H exp(i t sum A ZZ) H |0^N> -> (it)^{N/2} haf A ; (2) per-pair widths = haf of mixed kernel; (3) keeping every outcome: P(probe=1)=(1-prod cos 2theta_j)/2
# (4) Wick: haf(B B^T)=E prod (B g) -> low-rank shortcut for smooth 1-d kernels
import numpy as np, itertools
r=np.random.default_rng(0)
def match(v):
    if not v: yield []; return
    a=v[0]
    for k in range(1,len(v)):
        for m in match(v[1:k]+v[k+1:]): yield [(a,v[k])]+m
haf=lambda A: sum(np.prod([A[i,j] for i,j in m]) for m in match(list(range(len(A)))))
def state(T):
    N=len(T); e=1-2*((np.arange(2**N)[:,None]>>np.arange(N))&1); ph=np.exp(1j*sum(T[i,j]*e[:,i]*e[:,j] for i in range(N) for j in range(i)))/2**(N/2)
    s=ph.reshape([2]*N)
    for a in range(N): s=(np.take(s,[0],a)+np.take(s,[1],a),np.take(s,[0],a)-np.take(s,[1],a)); s=np.concatenate(s,a)/np.sqrt(2)
    return s.ravel()
X=r.normal(size=8); K=lambda s:np.exp(-(X[:,None]-X[None])**2/(2*s)); A=K(.7)
for t in (.2,.05,.0125): print('t',t,'circuit amplitude / ((it)^4 haf) =',np.round(state(t*A)[-1]/((1j*t)**4*haf(A)),4))
a=[.5,.3,.2]; S=[.2,.7,2.]; tot=sum(np.prod([a[w]*K(S[w])[i,j] for (i,j),w in zip(m,ws)]) for m in match(list(range(8))) for ws in itertools.product(range(3),repeat=4))
print('per-pair widths: explicit sum',tot,' haf of mixed kernel',haf(sum(u*K(s) for u,s in zip(a,S))))
T=.6*A; p=np.abs(state(T))**2; print('P(probe=1), all outcomes kept',p[(np.arange(256)&1)==1].sum(),' formula',.5*(1-np.prod(np.cos(2*T[0,1:]))))
from numpy.polynomial.hermite_e import hermegauss
for s in (1.12,.3):
    A=K(s); w,U=np.linalg.eigh(A); 
    for k in (3,4,5):
        B=(U*np.sqrt(np.maximum(w,0)))[:,-k:]; g,q=hermegauss(5); G=np.array(list(itertools.product(g,repeat=k))); Q=np.prod(np.array(list(itertools.product(q/q.sum(),repeat=k))),1); print('width',s,'rank',k,'shortcut/exact',round(float((Q*np.prod(G@B.T,1)).sum()/haf(A)),5))
