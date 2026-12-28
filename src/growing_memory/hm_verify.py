"""Full-amplitude, slope, sampling, pinching and balanced-history verification."""
from rc_verify import forward
import numpy as np
import memory as hm,hm_flat,hm_graph,recombine as rc,twopop as tp,dynamic as dy
def check():
    rng=np.random.default_rng(93270);err={};count=0
    def comp(k,x,y):err[k]=max(err.get(k,0.),np.max(abs(x-y)))
    for m in range(1,9):
        D=1<<m;W=np.array([[(-1.)**((k&j).bit_count()) for j in range(D)] for k in range(D)])
        for j in range(10):
            r,b=np.sqrt(rng.dirichlet(np.ones(D)*2,2))
            U=rng.normal(size=(min(6,D-1),D));U-=(U@r)[:,None]*r;U/=np.linalg.norm(U,axis=1)[:,None]
            ax=tp.Axis(r,U,rng.uniform(.01,1.,len(U)),256);F=dy.Frame(r)
            t=rng.uniform(.1,2.);p=rng.uniform(-1.6,1.6,4)
            if j==0:p[2:]=0.
            V,S=dy.seed(ax,b,t);v,s=V[0],S[0];X=hm.Data(F,v,s)
            P=hm_graph.phase(m);a,w=P*X.a,X.w
            A=forward(m,*p[:2]);B=forward(m,*p[2:]);xi=P*A[:,0]
            Z=W*((W*xi)@B);C=hm.Compiled(m,*p);q=C.laws(X,True)
            comp('Z',Z,C.Z);comp('filter',Z[:,0],hm.signature(m,*p))
            R=F.apply(np.eye(D)).T;E=R.T*w
            Y=E@Z+r[:,None]*a
            comp('coherent',(Y**2).sum(1),q['net'])
            comp('reference',((E@Z)**2).sum(1)+(a@a)*r*r,q['reference'])
            S1=hm.Sampler(X,p)
            forced=np.array([S1.draw(force=i)[1] for i in range(D)])
            comp('tree',forced,q['net']);count+=D
            if m<=6:
                ref=np.zeros(D)
                for mask in W:
                    Y=E@(W*((W*(xi*mask))@B))+r[:,None]*(a*mask)
                    ref+=(Y*Y).sum(1)/D
                comp('masked mean',ref,rc.laws(F,v,s,p)['deph'][0])
            if m%2==0:
                q0=hm.Compiled(m,np.pi/4,0.,np.pi/4,0.).laws(X)['net']
                comp('flat',hm_flat.law(X),q0)
            eps=1e-6;V,S=dy.seed(ax,b,[eps,-eps]);fd=[]
            for z,i in ((eps,0),(-eps,1)):
                pars=p.copy();pars[[0,2]]*=z/t
                fd.append(hm.Compiled(m,*pars).laws(hm.Data(F,V[i],S[i]))['net'])
            h=r@b;Kb=(ax.weights(.01)*(U@b))@U
            comp('gradient',(fd[0]-fd[1])/(2*eps),2*h*r*Kb)
            comp('slope',2*((np.sqrt(fd[0])-np.sqrt(fd[1]))@b)/eps,4*h*b@Kb)
    print(80,'dense checks',count,'forced leaf probabilities',err)
    for k,e in err.items():assert e < (1.e-7 if k in ('gradient','slope') else 1.e-11),k
if __name__=='__main__':check()
