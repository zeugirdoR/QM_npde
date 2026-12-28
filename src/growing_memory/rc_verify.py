"""Independent small full-Hilbert-space histories, pinching and local slope."""
import numpy as np
import recombine as rc,dynamic as dy,twopop as tp
def forward(m,b,d):
    D=1<<m;M=np.eye(D)
    for i in range(m):
        bit=1<<i
        for k in range(D):
            if k&bit:continue
            a=b+d*int(i>0 and bool(k&(bit>>1)))
            c,s=np.cos(a),np.sin(a)
            M[k],M[k+bit]=c*M[k]-s*M[k+bit],s*M[k]+c*M[k+bit]
    return M
def check():
    rng=np.random.default_rng(7481);err={}
    def comp(k,x,y):err[k]=max(err.get(k,0.),np.max(abs(x-y)))
    for m in range(1,7):
        D=1<<m;W=np.array([[(-1.)**((k&j).bit_count()) for j in range(D)] for k in range(D)])
        for j in range(12):
            r,b=np.sqrt(rng.dirichlet(np.ones(D)*2,2))
            U=rng.normal(size=(min(6,D-1),D));U-=(U@r)[:,None]*r;U/=np.linalg.norm(U,axis=1)[:,None]
            ax=tp.Axis(r,U,rng.uniform(.01,1.,len(U)),256);F=dy.Frame(r)
            t=rng.uniform(.1,2.);p=rng.uniform(-1.6,1.6,4);p[2:]=0. if j==0 else p[2:]
            V,S=dy.seed(ax,b,t);v,s=V[0],S[0]
            a,w=dy.fields(F,v,s)
            A=forward(m,*p[:2]);B=forward(m,*p[2:]);xi=A[:,0]
            Z=W*((W*xi)@B)
            G=Z@Z.T
            q=rc.laws(F,v,s,p);Q,Qd,g,c,z=rc.contract(F,a,w,p)
            comp('signal',Z@a,g[0]);comp('filter',Z[:,0],z[0])
            comp('diagonal',(xi*np.diag(B))@a,c[0])
            R=F.apply(np.eye(D)).T
            E=R.T*w
            comp('second moment',np.sum((E@G)*E,axis=1),Q[0])
            Y=E@Z+r[:,None]*a
            comp('coherent',(Y**2).sum(1),q['net'][0])
            ref=np.zeros(D)
            for mask in W:
                Y=E@(W*((W*(xi*mask))@B))+r[:,None]*(a*mask)
                ref+=(Y*Y).sum(1)/D
            comp('masked mean',ref,q['deph'][0])
            diagonal=np.zeros(D)
            for k in range(D):
                Y=E@((W[:,k]*xi[k])[:,None]*B[k]*W)
                Y[:,k]+=r*a[k]
                diagonal+=(Y**2).sum(1)
            comp('explicit histories',diagonal,q['deph'][0])
            eps=1e-6;V,S=dy.seed(ax,b,[eps,-eps])
            pars=np.stack([p.copy(),p.copy()]);pars[:,[0,2]]*=np.array([[eps/t],[-eps/t]])
            fd=rc.laws(F,V,S,pars)['net'];h=r@b;Kb=(ax.weights(.01)*(U@b))@U
            comp('gradient',(fd[0]-fd[1])/(2*eps),2*h*r*Kb)
            comp('slope',2*((np.sqrt(fd[0])-np.sqrt(fd[1]))@b)/eps,4*h*b@Kb)
    print(72,'dense checks',err)
    for k,e in err.items():assert e < (1.e-7 if k in ('gradient','slope') else 1.e-11),k
if __name__=='__main__':check()
