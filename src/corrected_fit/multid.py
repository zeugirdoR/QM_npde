"""n E H^2 in d dimensions, normal family with full covariance.  usage: multid.py [reps] [seed]"""
import os,sys; os.environ["OMP_NUM_THREADS"]=os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from scipy.special import gammaln
from multiprocessing import Pool
RHO=[.3,.4,.5,.6,.7,.8,.87,.92,.96]; LAM=[0,.25,.5,.75,1.]; BW=[.2*1.25**k for k in range(9)]
def draw(kind,n,d,r):
    if kind=="normal": return r.standard_normal((n,d))
    if kind=="skewed": a=4/.36; return (r.gamma(a,1,(n,d))-a)/a**.5
    if kind=="student 10": return r.standard_normal((n,d))/np.sqrt(r.chisquare(10,n)/10)[:,None]
    x=r.standard_normal((n,d)); x[:,1]+=.25*(x[:,0]**2-1); return x          # bent
def lpdf(kind,x):
    d=x.shape[1]; g=lambda y:-(y**2).sum(1)/2-d/2*np.log(2*np.pi)
    if kind=="normal": return g(x)
    if kind=="skewed": a=4/.36; u=np.maximum(x*a**.5+a,1e-300); return ((a-1)*np.log(u)-u-gammaln(a)+.5*np.log(a)).sum(1)
    if kind=="student 10": return gammaln((10+d)/2)-gammaln(5)-d/2*np.log(10*np.pi)-(10+d)/2*np.log1p((x**2).sum(1)/10)
    y=x.copy(); y[:,1]-=.25*(x[:,0]**2-1); return g(y)
def sq(a,b): return np.maximum((a**2).sum(1)[:,None]+(b**2).sum(1)-2*a@b.T,0)
def lmix(x,w,m,V):
    d=x.shape[1]; o=[]
    for k in range(len(w)): L=np.linalg.cholesky(V[k]); u=np.linalg.solve(L,(x-m[k]).T); o.append(np.log(w[k])-(u**2).sum(0)/2-np.log(np.diag(L)).sum()-d/2*np.log(2*np.pi))
    return np.array(o).T
def em(X,K,r):
    n,d=X.shape; S=np.cov(X.T,bias=True).reshape(d,d); best=None
    for s in range(3 if K>1 else 1):
        m=X[r.choice(n,K,replace=False)]; V=np.array([S]*K); w=np.full(K,1/K); old=-1e300
        for it in range(150):
            l=lmix(X,w,m,V); t=np.logaddexp.reduce(l,1); ll=t.sum()
            if ll-old<1e-2 and it>5: break
            old=ll; c=np.exp(l-t[:,None]); q=c.sum(0)+1e-9; w=q/n; m=(c.T@X)/q[:,None]; a=2/np.sqrt(n)
            V=np.array([((c[:,k,None]*(X-m[k])).T@(X-m[k])+a*S)/(q[k]+a) for k in range(K)])
        if best is None or ll>best[0]: best=(ll,w,m,V)
    return best
def rep(a):
    kind,d,n,seed=a; r=np.random.default_rng(seed); X=draw(kind,n,d,r); mu=X.mean(0); L=np.linalg.cholesky(np.cov(X.T,bias=True).reshape(d,d))
    # integrate with half the points from the truth and half from the fitted normal; q = estimate / truth
    Y=np.concatenate([draw(kind,1500,d,r),mu+r.standard_normal((1500,d))@L.T]); lf=lpdf(kind,Y); Z=np.linalg.solve(L,(X-mu).T).T; z=np.linalg.solve(L,(Y-mu).T).T; ld=np.log(np.diag(L)).sum()
    lb=-(z**2).sum(1)/2-d/2*np.log(2*np.pi)-ld; lm=np.logaddexp(lf,lb)-np.log(2); rf=np.exp((lf-lm)/2); lf=lm; base=np.exp(lb-lm); H=lambda q:.5*((np.sqrt(q)-rf)**2).mean(); o={"fit":H(base)}; C=[];Q=[];P=[]
    def M(rho,u,v): q=1-rho*rho; return np.exp(-(rho*rho*((u**2).sum(1)[:,None]+(v**2).sum(1))-2*rho*u@v.T)/(2*q))/q**(d/2)
    for rho in RHO:
        R=M(rho,z,Z).mean(1); G=M(rho,Z,Z); G=(G.sum(1)-np.diag(G))/(n-1)
        for l in LAM: C.append(np.log(np.maximum(1-l+l*G,1e-12)).sum()); Q.append(1-l+l*R); P.append(.5/len(RHO) if l==0 else .5/len(RHO)/4); o[("o",l,rho)]=H(base*Q[-1])
    C=np.array(C); k=C.argmax(); o["cv"]=H(base*Q[k]); w=np.array(P)*np.exp(C-C.max()); o["avg"]=H(base*(w@np.array(Q))/w.sum())
    D=sq(z,Z)
    for b in BW: o[("k",b)]=H(np.exp(-D/2/b**2).mean(1)/(b*np.sqrt(2*np.pi))**d*np.exp(-ld-lf))
    bb=None
    for K in (1,2,3):
        f=em(X,K,r); bic=-2*f[0]+(K-1+K*d+K*d*(d+1)/2)*np.log(n)
        if bb is None or bic<bb[0]: bb=(bic,f)
    o["mix"]=H(np.exp(np.logaddexp.reduce(lmix(Y,*bb[1][1:]),1)-lf)); return o
if __name__=="__main__":
    reps=int(sys.argv[1]) if len(sys.argv)>1 else 48; seed=int(sys.argv[2]) if len(sys.argv)>2 else 1; NS=(200,1000)
    jobs=[(c,d,n,seed*10**6+1000*d+r) for n in NS[::-1] for d in (2,3,5) for c in ("normal","skewed","student 10","bent") for r in range(reps)]
    with Pool(20) as p: res=p.map(rep,jobs,chunksize=2)
    D={}
    for j,o in zip(jobs,res): D.setdefault(j[:3],[]).append(o)
    print("%-11s %2s %5s %8s %15s %15s %8s %8s %8s"%("truth","d","n","fit","self-tuned","averaged","kernel","mix BIC","oracle"))
    for c in ("normal","skewed","student 10","bent"):
        for d in (2,3,5):
            for n in NS:
                R=D[c,d,n]; m=lambda k:n*np.mean([q[k] for q in R]); e=lambda k:"%.3f(%.3f)"%(m(k),n*np.std([q[k]-q["fit"] for q in R])/np.sqrt(reps))
                print("%-11s %2d %5d %8.3f %15s %15s %8.3f %8.3f %8.3f"%(c,d,n,m("fit"),e("cv"),e("avg"),min(m(("k",b)) for b in BW),m("mix"),min(m(("o",l,q)) for l in LAM for q in RHO)))
