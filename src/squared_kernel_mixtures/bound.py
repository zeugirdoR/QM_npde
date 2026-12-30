"""Finite-sample bound with known labels and weights: 2E H^2 <= 2(K g2 - 1)/n at the mixture; and p_k <= 1/(sqrt2 sd) for real s."""
import numpy as np
from limits import nd
r=np.random.default_rng(3); worst=0; pk=0
for t in range(60):
    K=r.integers(1,5); w=r.dirichlet(np.ones(K)*2); w=np.maximum(w,.05); w/=w.sum(); m=np.sort(r.uniform(-5,5,K)); sd=r.uniform(.5,1.5,K); n=int(r.choice([5,20,80])); th=r.choice([0,.5,.9])
    x=np.linspace(-14,14,1400); h=x[1]-x[0]; f0=sum(w[k]*nd(x,m[k],sd[k]**2) for k in range(K)); g2=2*np.cos(th/2)/np.sqrt(2*np.cos(th)); E=0; R=60
    for _ in range(R):
        z=r.choice(K,n,p=w); X=r.normal(m[z],sd[z]); c=np.array([w[k]*nd(X,m[k],sd[k]**2) for k in range(K)]); c/=c.sum(0); p=0
        for k in range(K):
            a=abs(np.exp(-(x[:,None]-X[None,:])**2/(2*sd[k]**2*np.exp(1j*th)))@c[k])**2; a/=a.sum()*h; p=p+w[k]*a
            if th==0: pk=max(pk,a.max()*sd[k]*2**.5)
        E+=((np.sqrt(p)-np.sqrt(f0))**2).sum()*h/R
    worst=max(worst,E/(2*(K*g2-1)/n))
print("largest (risk)/(bound) over 60 random mixtures: %.3f;  largest sup p_k * sqrt2 sd_k (real): %.3f"%(worst,pk))
