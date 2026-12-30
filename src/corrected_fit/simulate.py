"""n E H^2 of density estimators when a parametric family is nearly right.  usage: simulate.py [reps] [seed] [names...]"""
import os,sys; os.environ["OMP_NUM_THREADS"]=os.environ["OPENBLAS_NUM_THREADS"]="1"
from families import *
from multiprocessing import Pool
T=np.linspace(-6.5,6.5,261); W=phi(T)*(T[1]-T[0])
def grid(d): return np.where(T<0,d.ppf(sp.ndtr(T)),d.isf(sp.ndtr(-T)))
RHO=[.5,.6,.7,.8,.87,.92,.96,.98,.99,.995]; LAM=[0,.25,.5,.75,1.]; FR=(.5,.8)
BW=[.13*1.3**k for k in range(9)]
class LogitN:
    def __init__(s,m,v): s.m,s.v=m,v
    def rvs(s,n,random_state): return sp.expit(random_state.normal(s.m,s.v,n))
    def ppf(s,u): return sp.expit(s.m+s.v*sp.ndtri(u))
    def isf(s,u): return sp.expit(s.m-s.v*sp.ndtri(u))
    def pdf(s,x): return phi((sp.logit(x)-s.m)/s.v)/s.v/(x*(1-x))
# name: (fitted family, truth, natural scale for the competitors)
CASES={"normal | true":("normal",st.norm(),"x"),"normal | skewed gamma":("normal",st.gamma(16),"x"),"normal | logistic":("normal",st.logistic(),"x"),
 "exponential | true":("exponential",st.expon(),"log"),"exponential | Weibull 1.15":("exponential",st.weibull_min(1.15),"log"),
 "gamma | true":("gamma",st.gamma(3),"log"),"gamma | lognormal .5":("gamma",st.lognorm(.5),"log"),"gamma | Weibull 2":("gamma",st.weibull_min(2),"log"),
 "weibull | gamma 4":("weibull",st.gamma(4),"log"),"beta | true":("beta",st.beta(2,3),"logit"),"beta | logit-normal .7":("beta",LogitN(.3,.7),"logit"),
 "student | true":("student",st.t(5),"x"),"student | skewed (SU)":("student",st.johnsonsu(-.35,1.7),"x"),"logistic | normal":("logistic",st.norm(),"x")}
TR={"x":(lambda x:x,lambda x:np.ones_like(x)),"log":(np.log,lambda x:1/x),"logit":(sp.logit,lambda x:1/x/(1-x))}
def em(Y,K,r):
    n=len(Y); S=Y.var(); a=1/np.sqrt(n); best=None; so=np.sort(Y)
    for s in range(1 if K==1 else 3):
        m=so[((np.arange(K)+.5)/K*n).astype(int)] if s==0 else r.choice(Y,K); v=np.full(K,S/(K*K)); w=np.full(K,1/K); old=-1e300
        for it in range(200):
            c=w*np.exp(-(Y[:,None]-m)**2/2/v)/np.sqrt(2*np.pi*v); t=c.sum(1)+1e-300; ll=np.log(t).sum(); pl=ll-a*(S/v+np.log(v/S)).sum()
            if pl-old<5e-3: break
            old=pl; c/=t[:,None]; q=c.sum(0)+1e-12; w=q/n; m=(c*Y[:,None]).sum(0)/q; v=((c*(Y[:,None]-m)**2).sum(0)+2*a*S)/(q+2*a)
        if best is None or pl>best[0]: best=(pl,ll,w,m,v)
    return best[1:]
def rep(a):
    name,n,seed=a; r=np.random.default_rng(seed); fam,d,sc=CASES[name]; x=grid(d); f=d.pdf(x); X=d.rvs(n,random_state=r); H=lambda q:max(0,1-(np.sqrt(np.maximum(q,0))*W).sum())
    th=FAM[fam][0](X); F=FAM[fam][1](th); z=score(F,x); Z=score(F,X); base=F.pdf(x)/f; out={}
    out["fit"]=H(base); best=(-1e300,); C=[]; Q=[]
    for rho in RHO:
        R=mehler(rho,z,Z).mean(1); L=mehler(rho,Z,Z); L=(L.sum(1)-np.diag(L))/(n-1)
        for l in LAM:
            cv=np.log(np.maximum(1-l+l*L,1e-12)).sum()
            if cv>best[0]+1e-9: best=(cv,l,rho)
            C.append(cv); Q.append(1-l+l*R); h=H(base*Q[-1]); out[("o",l,rho)]=h
            if (l,rho)==FR: out["fixed"]=h
    # average over the settings, weights = leave-one-out likelihood times a prior: half on the plain fit
    C=np.array(C); pr=np.array([1/len(RHO)/2 if l==0 else .5/len(RHO)/(len(LAM)-1) for _ in RHO for l in LAM]); w=pr*np.exp(C-C.max()); w/=w.sum(); out["avg"]=H(base*(w@np.array(Q)))
    out["cv"]=out[("o",best[1],best[2])]; out["l"]=best[1]
    psi=np.exp(-(z[:,None]-Z)**2/2).mean(1); N=np.sqrt(np.pi)*np.exp(-(Z[:,None]-Z)**2/4).mean(); out["square"]=H(base*psi**2/N/phi(z))
    for s in {"x",sc}:
        g,J=TR[s]; y,Y=g(x),g(X); sd=Y.std()
        for b in BW: out[("k",s,b)]=H(np.exp(-((y[:,None]-Y)/(b*sd))**2/2).mean(1)/(b*sd*np.sqrt(2*np.pi))*J(x)/f)
    g,J=TR[sc]; y,Y=g(x),g(X); bb=None
    for K in (1,2,3,4):
        ll,w,m,v=em(Y,K,r); bic=-2*ll+(3*K-1)*np.log(n)
        if bb is None or bic<bb[0]: bb=(bic,(w*np.exp(-(y[:,None]-m)**2/2/v)/np.sqrt(2*np.pi*v)).sum(1))
    out["mix"]=H(bb[1]*J(x)/f); return out
if __name__=="__main__":
    reps=int(sys.argv[1]) if len(sys.argv)>1 else 100; seed=int(sys.argv[2]) if len(sys.argv)>2 else 1; names=sys.argv[3:] or list(CASES); NS=(100,300,1000)
    jobs=[(c,n,seed*10**6+1000*i+r) for c in names for i,n in enumerate(NS) for r in range(reps)]; order=np.argsort([-j[1] for j in jobs],kind="stable")
    with Pool(24) as P: res=P.map(rep,[jobs[i] for i in order],chunksize=4)
    D={}
    for i,o in zip(order,res): D.setdefault(jobs[i][:2],[]).append(o)
    print("n E H^2, %d samples each. Correction with fixed blend %.2f, r %.2f; self-tuned = blend and r chosen by leave-one-out likelihood; averaged = weighted by it; oracle = best blend and r in hindsight; kernel = best bandwidth in hindsight\n(se of the difference from the plain fit in brackets)"%(reps,*FR))
    print("%-27s%5s %8s %15s %15s %15s %15s %8s %8s %8s %8s"%("fitted | truth","n","fit","corrected","self-tuned","averaged","squared","kernel","kern.nat","mix BIC","oracle"))
    for c in names:
        for n in NS:
            R=D[c,n]; m=lambda k:n*np.mean([q[k] for q in R]); d=lambda k:"%.3f(%.3f)"%(m(k),n*np.std([q[k]-q["fit"] for q in R])/np.sqrt(reps)); sc=CASES[c][2]
            print("%-27s%5d %8.3f %15s %15s %15s %15s %8.3f %8.3f %8.3f %8.3f"%(c if n==NS[0] else "",n,m("fit"),d("fixed"),d("cv"),d("avg"),d("square"),min(m(("k","x",b)) for b in BW),min(m(("k",sc,b)) for b in BW),m("mix"),min(m(("o",l,q)) for l in LAM for q in RHO)))
