"""First order, one component: can an ordinary corrected fit do at least as well as the squared kernel everywhere?
linear blend: p = f_fit (1-l+l R), R = (kernel average, width c)/(K*f_fit)."""
import numpy as np
from limits import *
S=Mix([1.],[0],[1],h=.05); S.fit(); x=S.x; h=S.h; W=S.f0*h; D=x[:,None]-x[None,:]
def blend(l,c):
    K=exp(-D**2/2/c); m=K@(S.f0*h); d=l*(K/m[:,None]-1)
    def F(t): f=S.dens(t); return f*(1-l+l*(m/(K@(f*h))))
    e=(S.f0[:,None]*d+S.grad(F,S.th()).T@S.IF)/(2*S.f0[:,None]); return e-W@e      # normalized
def gs(k):
    from numpy.polynomial.hermite_e import hermeval; return S.perp(hermeval(x,[0]*k+[1]))
G={k:gs(k) for k in range(3,13)}
B=np.array([G[k] for k in G]).T
def allbias(eta):          # matrix of the squared bias on span(He3..He12); fitted gives I/8
    R=(eta@(B*W[:,None])-B/2); return (R*W[:,None]).T@R/2
sq={th:S.born(th) for th in (0,.35,.7)}
if __name__=="__main__":
    r=np.random.default_rng(0); X=r.gamma(4/.25,1,60)*.25**.5/2; m,v=X.mean(),X.var(); t=np.arange(m-9*v**.5,m+12*v**.5,.01); nd_=np.exp(-(t-m)**2/2/v); dev=0
    for th in (0,.6):
        s=v*np.exp(1j*th); psi=np.exp(-(t[:,None]-X)**2/2/s).mean(1); psi0=np.sqrt(s/(s+v))*np.exp(-(t-m)**2/2/(s+v)); a=abs(psi)**2; b=nd_*abs(psi/psi0)**2; dev=max(dev,abs(a/a.sum()-b/b.sum()).max()/(a/a.sum()).max())
    print("exact identity: squared kernel = fitted normal x |ratio|^2, one skewed sample of 60, largest relative gap %.0e"%dev)
    print("blend 2, width 1 has the influence function of the squared kernel:",abs(blend(2,1.)-sq[0])[abs(x)<4][:,abs(x)<4].max())
    print("fitted          C %.4f  bias/8th He3..He6: 1 1 1 1"%S.var(S.fit()))
    for th,e in sq.items(): A=allbias(e); print("squared th=%.2f  C %.4f  8*bias He3..He6 %s"%(th,S.var(e),np.round(8*np.diag(A)[:4],3)))
    A0=allbias(sq[0]); C0=S.var(sq[0]); res=[]
    for c in np.arange(.3,1.5,.1):
        for l in np.arange(.1,2.4,.1):
            e=blend(l,c); C=S.var(e)
            if C<=C0:
                A=allbias(e); gap=np.linalg.eigvalsh(A0-A).min(); res.append((gap,l,c,C,*(8*np.diag(A)[:4])))
    res.sort(reverse=True); print("ordinary blends with C <= %.4f, by worst-case advantage over all directions in He3..He12"%C0)
    for r in res[:5]: print("  min gap %+.4f  blend %.2f width^2 %.2f  C %.4f  8*bias %s"%(*r[:4],np.round(r[4:],3)))
