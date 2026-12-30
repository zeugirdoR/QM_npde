"""Checks of the formulas.  (1) exact risk with a fixed guess, (2) first-order risk with a fitted guess against simulation."""
import os; os.environ["OMP_NUM_THREADS"]="2"
from families import *
from simulate import CASES
t=np.linspace(-14,14,1401); w=phi(t)*(t[1]-t[0]); r=np.random.default_rng(0)
print("(1) operator norm: sum of r^2k against quadrature"); 
for rho in (.5,.8): M=mehler(rho,t,t); print("   r=%.1f  %.5f  %.5f"%(rho,rho**2/(1-rho**2),w@((M-1)**2)@w))
# guess = N(0,1); truth = .6 N(-.6,.64)+.4 N(.9,.5): exact risk against simulation
f=lambda x:.6*phi((x+.6)/.8)/.8+.4*phi((x-.9)/.5**.5)/.5**.5; g=f(t)/phi(t)-1
for lam,rho,n in ((.5,.8,50),(1.,.6,20)):
    M=mehler(rho,t,t); Tg=M@(w*g); bias=w@(g-lam*Tg)**2; V=((M**2*w[:,None]).sum(0)*w*(1+g)).sum()-1-w@Tg**2-2*(w@Tg); ex=bias+lam**2*V/n; S=[]
    for _ in range(4000):
        c=r.random(n)<.6; Z=np.where(c,r.normal(-.6,.8,n),r.normal(.9,.5**.5,n)); q=1-lam+lam*mehler(rho,t[::7],Z).mean(1); S.append((w[::7]*7)@(q-f(t[::7])/phi(t[::7]))**2)
    print("   blend %.1f r %.1f n %d: exact %.5f, simulated %.5f (%.5f); the guess itself %.5f"%(lam,rho,n,ex,np.mean(S),np.std(S)/4000**.5,w@g**2))
print("(2) first order, blend .5, r .8, n = 100: n E H^2 predicted p/8 + n|g|^2/8 (fit) and p/8 + l^2|T(1-P)|^2/8 + n|(1-lT)g|^2/8 (corrected)")
lam,rho=.5,.8; M=mehler(rho,T,T)
for c,(fam,d,_) in CASES.items():
    fit,mk=FAM[fam]; th=fit(d.rvs(400000,random_state=r)); F=mk(th); x=grid(F); U=tangent(fam,th); g=2*(np.sqrt(np.maximum(d.pdf(x)/F.pdf(x),0))-1); g=g-g@W; g=g-U.T@(U@(W*g)); p=len(th)/8
    print("   %-27s fit %.3f  corrected %.3f"%(c,p+100*(W@g**2)/8,p+lam**2*excess(U,rho)/8+100*(W@(g-lam*(M@(W*g)))**2)/8))
