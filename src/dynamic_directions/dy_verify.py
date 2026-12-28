"""Direct joint checks on signed random inputs, first derivatives, sampler and controls."""
import numpy as np
import dynamic as dy,twopop as tp,dy_gates as gt,turns
def run():
    rng=np.random.default_rng(571902)
    errs=dict(joint=0.,pinch=0.,sampler=0.,gradient=0.,slope=0.,bound=0.)
    def compare(k,a,b):errs[k]=max(errs[k],float(np.max(np.abs(a-b))))
    n=0
    for m in range(1,7):
        D=2**m
        for j in range(12):
            r,b=np.sqrt(rng.dirichlet(np.ones(D)*1.4,2))
            U=rng.normal(size=(min(5,D-1),D));U-=(U@r)[:,None]*r;U/=np.linalg.norm(U,axis=1)[:,None]
            ax=tp.Axis(r,U,rng.uniform(.005,1.,len(U)),256);F=dy.Frame(r)
            t=rng.uniform(.05,2.);beta=rng.uniform(-.6,.6);delta=rng.uniform(-1.4,1.4);L=rng.integers(0,m+1)
            v,s=dy.seed(ax,b,t);v=v[0];s=s[0];a,w=dy.fields(F,v,s)
            xi=dy.paths(m,beta,delta,L);q=dy.laws(F,v,s,xi,True)
            edges=[(u,t*p/4,0.) for u,p in zip(U,ax.weights(.01))]*4
            Z=gt.reference(r,b,edges,beta,delta,L)
            compare('joint',(Z*Z).sum(1),q['net'][0])
            old=np.outer(r,a);new=Z-old
            compare('pinch',np.sum(old**2+new**2,axis=1),q['deph'][0])
            compare('pinch',np.sum(old**2+new**2,axis=1)+2*old[:,0]*new[:,0],q['residual'][0])
            # Sum all conditionals with their exact probabilities, including zero-mass columns.
            pj=a*a+(s@s)*xi[0]**2
            compare('sampler',pj,(Z*Z).sum(0))
            P=np.zeros(D)
            for k in np.flatnonzero(pj>0):
                mask=np.array([1.-2.*((i&int(k)).bit_count()%2) for i in range(D)])
                col=r*a[k]+xi[0,k]*F.apply(w*mask,True)
                P+=pj[k]*(col**2/pj[k])
            compare('sampler',P,q['net'][0])
            e=1e-6
            V,S=dy.seed(ax,b,[e,-e]);X=dy.paths(m,[e*beta/t,-e*beta/t],delta,L)
            fd=dy.laws(F,V,S,X)['net'];h=b@r;Kb=(ax.weights(.01)*(U@b))@U
            compare('gradient',(fd[0]-fd[1])/(2*e),2*h*r*Kb)
            compare('slope',2*((np.sqrt(fd[0])-np.sqrt(fd[1]))@b)/e,4*h*b@Kb)
            bound=np.linalg.norm(s)*np.linalg.norm(a[1:])*np.linalg.norm(xi[0,1:])
            compare('bound',max(0.,abs(q['net']-q['residual']).sum()/2-bound),0.)
            n+=1
    assert max(errs[k] for k in ('joint','pinch','sampler','bound'))<1.e-11 and max(errs.values())<1.e-7
    print(n,'random cases',errs)
if __name__=='__main__':run()
