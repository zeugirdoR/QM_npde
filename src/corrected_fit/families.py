"""Parametric families with maximum likelihood fits, and the corrected fit in normal-score coordinates."""
import numpy as np
from scipy import stats as st, special as sp
from scipy.optimize import minimize_scalar
phi=lambda t: np.exp(-t*t/2)/np.sqrt(2*np.pi)
def fit_normal(X): return (X.mean(),X.std())
def fit_expon(X): return (X.mean(),)
def fit_gamma(X):
    s=np.log(X.mean())-np.log(X).mean(); a=(3-s+np.sqrt((s-3)**2+24*s))/(12*s)
    for _ in range(20): a=1/(1/a+(-s+np.log(a)-sp.digamma(a))/(a*a*(1/a-sp.polygamma(1,a))))
    return (a,X.mean()/a)
def fit_weibull(X):
    l=np.log(X); m=l.mean(); k=1.2/l.std()
    for _ in range(40):
        w=np.exp(k*(l-l.max())); A=w.sum(); B=(w*l).sum(); C=(w*l*l).sum(); g=B/A-1/k-m; k-=g/(C/A-(B/A)**2+1/k**2)
    return (k,np.exp(l.max())*(np.exp(k*(l-l.max())).mean())**(1/k))
def fit_beta(X):
    g1,g2=np.log(X).mean(),np.log1p(-X).mean(); m,v=X.mean(),X.var(); c=m*(1-m)/v-1; a,b=m*c,(1-m)*c
    for _ in range(50):
        r=np.array([g1-sp.digamma(a)+sp.digamma(a+b),g2-sp.digamma(b)+sp.digamma(a+b)]); q=sp.polygamma(1,a+b)
        J=np.array([[q-sp.polygamma(1,a),q],[q,q-sp.polygamma(1,b)]]); d=np.linalg.solve(J,r); a=max(a-d[0],a/3); b=max(b-d[1],b/3)
    return (a,b)
def fit_student(X):
    def inner(nu,it=60):
        m,s2=np.median(X),X.var()*.7
        for _ in range(it):
            w=(nu+1)/(nu+(X-m)**2/s2); m2=(w*X).sum()/w.sum(); s2n=(w*(X-m2)**2).mean()
            if abs(m2-m)+abs(s2n-s2)<1e-7: m,s2=m2,s2n; break
            m,s2=m2,s2n
        return m,s2
    def nll(q): nu=np.exp(q); m,s2=inner(nu); return -(st.t.logpdf((X-m)/np.sqrt(s2),nu)-.5*np.log(s2)).sum()
    nu=np.exp(minimize_scalar(nll,bounds=(np.log(1.5),np.log(200)),method='bounded',options=dict(xatol=.01)).x); m,s2=inner(nu,300); return (nu,m,np.sqrt(s2))
def fit_logistic(X):
    m,s=X.mean(),X.std()*.55
    for _ in range(200):
        z=(X-m)/s; t=np.tanh(z/2); m2=m+s*2*t.mean()*1.5; s2=s*(z*t).mean()
        if abs(m2-m)+abs(s2-s)<1e-9: break
        m,s=m2,s2
    return (m,s)
FAM={"normal":(fit_normal,lambda t:st.norm(*t)),"exponential":(fit_expon,lambda t:st.expon(scale=t[0])),"gamma":(fit_gamma,lambda t:st.gamma(t[0],scale=t[1])),
     "weibull":(fit_weibull,lambda t:st.weibull_min(t[0],scale=t[1])),"beta":(fit_beta,lambda t:st.beta(*t)),"student":(fit_student,lambda t:st.t(t[0],t[1],t[2])),"logistic":(fit_logistic,lambda t:st.logistic(*t))}
def score(d,x):
    c=d.cdf(x); s=d.sf(x); return np.where(c<.5,sp.ndtri(np.clip(c,1e-300,1)),-sp.ndtri(np.clip(s,1e-300,1)))
def mehler(r,z,y):          # density ratio of the pair with correlation r; keeps the normal density unchanged
    q=1-r*r; return np.exp(-(r*r*(z[:,None]**2+y[None,:]**2)-2*r*z[:,None]*y[None,:])/(2*q))/np.sqrt(q)
T=np.linspace(-6.5,6.5,521); W=phi(T)*(T[1]-T[0])
def grid(d): return np.where(T<0,d.ppf(sp.ndtr(T)),d.isf(sp.ndtr(-T)))
def tangent(fam,th):
    """scores of the parameters on the grid, orthonormal"""
    mk=FAM[fam][1]; d=mk(th); x=grid(d); S=[]
    for j in range(len(th)):
        e=1e-4*max(1,abs(th[j])); a=list(th); b=list(th); a[j]+=e; b[j]-=e; S.append((mk(a).logpdf(x)-mk(b).logpdf(x))/(2*e))
    S=np.array(S); L=np.linalg.cholesky((S*W)@S.T); return np.linalg.solve(L,S)
def excess(U,r):
    """|T(1-P)|^2 for the correction operator T and the projection P on the parameter directions; U orthonormal rows"""
    M=mehler(r,T,T)-1; TU=(M*W)@U.T; return ((M*W)*M).sum(1)@W-(TU**2).sum(1)@W
