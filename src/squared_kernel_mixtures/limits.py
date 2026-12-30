"""First-order risk of squared-kernel mixtures near a Gaussian mixture, by quadrature."""
import numpy as np, sys
from numpy import exp, sqrt, pi
from scipy.special import ndtr, ndtri
def nd(x,m,v): return exp(-(x-m)**2/2/v)/sqrt(2*pi*v)
class Mix:
    def __init__(s, w, m, v, h=.03):
        s.w,s.m,s.v=map(lambda a:np.array(a,float),(w,m,v)); s.K=len(w)
        sd=sqrt(s.v); s.x=np.arange((s.m-7.5*sd).min(),(s.m+7.5*sd).max(),h*sd.min()*2); s.h=s.x[1]-s.x[0]
        s.f0=s.dens(s.th()); 
    def th(s): return np.concatenate([s.w[:-1],s.m,s.v])
    def un(s,t): K=s.K; w=np.append(t[:K-1],1-t[:K-1].sum()); return w,t[K-1:2*K-1],t[2*K-1:]
    def comp(s,t): w,m,v=s.un(t); return np.array([w[k]*nd(s.x,m[k],v[k]) for k in range(s.K)])
    def dens(s,t): return s.comp(t).sum(0)
    def grad(s,F,t):
        out=[]
        for j in range(len(t)):
            e=1e-4; a=t.copy(); b=t.copy(); a[j]+=e; b[j]-=e; out.append((F(a)-F(b))/(2*e))
        return np.array(out)
    def fit(s):
        t=s.th(); s.sc=s.grad(s.dens,t)/s.f0; s.I=(s.sc*s.f0*s.h)@s.sc.T; s.IF=np.linalg.solve(s.I,s.sc)
        return .5*s.sc.T@s.IF                      # eta(x,y)
    def born(s,theta=0.,known=False):
        t0=s.th(); x=s.x; h=s.h; D=x[:,None]-x[None,:]
        def parts(t):
            w,m,v=s.un(t); c=s.comp(t); r=c/c.sum(0)
            Ks=[exp(-D**2/(2*v[k]*np.exp(1j*theta))) for k in range(s.K)]
            return r,Ks
        def F(t):
            r,Ks=parts(t); p=0
            for k in range(s.K):
                psi=Ks[k]@(r[k]*s.f0*h); a=abs(psi)**2; p=p+(r[k]*s.f0*h).sum()*a/(a.sum()*h)
            return p
        r,Ks=parts(t0); s.err=abs(F(t0)-s.f0).max()
        dp=0
        for k in range(s.K):
            m=Ks[k]@(r[k]*s.f0*h); N=(abs(m)**2).sum()*h; wk=(r[k]*s.f0*h).sum()
            d=r[k][None,:]*Ks[k]-m[:,None]
            q=2*(m.conj()[:,None]*d).real/N; q-= (abs(m)**2/N)[:,None]*q.sum(0)*h
            dp=dp+wk*q+(r[k]-wk)[None,:]*(abs(m)**2/N)[:,None]
        if not known: dp=dp+s.grad(F,t0).T@s.IF
        return dp/(2*s.f0[:,None])
    def scores(s,theta=0.):
        """normal scores: z = Phi^-1(F(x)), squared kernel with |s|=1 in z, map back"""
        x=s.x;h=s.h
        def cdf(t): w,m,v=s.un(t); return sum(w[k]*ndtr((x-m[k])/sqrt(v[k])) for k in range(s.K))
        def surv(t): w,m,v=s.un(t); return sum(w[k]*ndtr(-(x-m[k])/sqrt(v[k])) for k in range(s.K))
        def Z(t): c=cdf(t); return np.where(c<.5,ndtri(np.maximum(c,1e-300)),-ndtri(np.maximum(surv(t),1e-300)))
        sc=np.exp(1j*theta)
        def F(t):
            z=Z(t); f=s.dens(t); psi=exp(-(z[:,None]-z[None,:])**2/2/sc)@(s.f0*h); q=abs(psi)**2; p=q*f/nd(z,0,1); return p/(p.sum()*h)
        t0=s.th(); z=Z(t0); M=exp(-(z[:,None]-z[None,:])**2/2/sc); m=M@(s.f0*h); d=M-m[:,None]
        J=s.f0/nd(z,0,1); N=(abs(m)**2*J).sum()*h
        q=2*(m.conj()[:,None]*d).real/N*J[:,None]; q-=(abs(m)**2*J/N)[:,None]*q.sum(0)*h
        return (q+s.grad(F,t0).T@s.IF)/(2*s.f0[:,None])
    def var(s,eta): W=s.f0*s.h; return (W@eta**2@W)/2     # limit of n E H^2
    def bias(s,eta,g): W=s.f0*s.h; Tg=eta@(g*W); return (W@(Tg-g/2)**2)/2
    def perp(s,g):
        W=s.f0*s.h; g=g-g@W; g=g-s.IF.T@(s.sc@(g*W)); return g/sqrt(W@g**2)
    def he(s,k,j):
        z=(s.x-s.m[k])/sqrt(s.v[k]); H={3:z**3-3*z,4:z**4-6*z*z+3}[j]; return s.w[k]*nd(s.x,s.m[k],s.v[k])/s.f0*H/sqrt({3:6,4:24}[j])
if __name__=="__main__":
    S=Mix([1.],[0],[1]); e=S.fit(); b=S.born(); print("one component: fitted %.4f squared %.4f (theory .25, .28446)"%(S.var(e),S.var(b)))
    for lab,(w,m,v) in {**{f"equal, distance {d}":([.5,.5],[0,d],[1,1]) for d in (1.5,2,2.5,3,4,6)},"weights .3/.7, d=3":([.3,.7],[0,3],[1,1]),"sd 1 and .5, d=3":([.5,.5],[0,3],[1,.25]),"three, spacing 3":([1/3]*3,[0,3,6],[1]*3)}.items():
        S=Mix(w,m,v,h=.05); e=S.fit(); b=S.born(); z=S.scores(); k=S.born(known=True)
        out=f"{lab:22s} exact {S.err:.0e} | nEH2 fitted {S.var(e):.3f} ({(3*S.K-1)/8:.3f}) label {S.var(b):.3f} scores {S.var(z):.3f} label,known par {S.var(k):.3f}"
        for nm,g in {"skew":S.perp(sum(S.he(q,3) for q in range(S.K))),"skew first":S.perp(S.he(0,3)),"kurt":S.perp(sum(S.he(q,4) for q in range(S.K)))}.items():
            f=S.bias(e,g)
            def thr(eta): B=S.bias(eta,g); return (S.var(eta)-S.var(e))/(f-B) if B<f else np.inf
            out+=f"\n      {nm:10s} bias fitted {f:.4f} label {S.bias(b,g):.4f} scores {S.bias(z,g):.4f} | wins when b2 > label {thr(b):.2f} scores {thr(z):.2f}"
        print(out,flush=True)
