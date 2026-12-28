"""Check the entire unconditional law with separate contraction orders."""
import numpy as np
import op,op_direct,op_gates as gates,hm_graph,dynamic as dy,twopop as tp,memory as hm
from rc_verify import forward
def check():
    rng=np.random.default_rng(919155);errors={};count=0
    def compare(k,x,y):errors[k]=max(errors.get(k,0),float(np.max(abs(x-y))))
    for m in range(1,9):
        D=1<<m;W=np.array([[(-1.)**((k&j).bit_count()) for j in range(D)] for k in range(D)])
        for step in range(8):
            r,b=np.sqrt(rng.dirichlet(np.ones(D)*2,2));t=rng.uniform(.2,2.)
            U=rng.normal(size=(min(5,D-1),D));U-=(U@r)[:,None]*r;U/=np.linalg.norm(U,axis=1)[:,None]
            ax=tp.Axis(r,U,rng.uniform(.01,1.,len(U)),256);F=dy.Frame(r)
            v,s=dy.seed(ax,b,t);X=hm.Data(F,v[0],s[0])
            angles=tuple(rng.uniform(-2.,2.,4)) if step else op.P[1:];theta=rng.uniform(-1.6,1.6)
            a1=forward(m,*angles[:2]);a2=forward(m,*angles[2:]);P=hm_graph.phase(m)
            xi=a1[:,0]*P;u=P*X.a
            Z=W*((W*xi)@a2);state=Z*X.w[:,None];state[0]=u
            even,odd=gates._operators(D,theta)
            T=F.apply(np.eye(D))@(even+odd);expected=((T@state)**2).sum(1)
            poly=op.poly(X,'net',angles)
            compare('full',expected,op.evaluate(poly,theta))
            compare('U',even+odd,op.rotate(np.eye(D),theta).T)
            compare('pinch',T**2@(state**2).sum(1),op.evaluate(op.poly(X,'pinch',angles),theta))
            compare('twirl',op.evaluate(poly,theta,True),.5*(expected+op.evaluate(poly,-theta)))
            S=op.Sampler(X,theta,angles);columns=np.stack([S.conditional(j) for j in range(D)],axis=1)
            compare('joint probabilities',columns,(T@state)**2)
            compare('B marginal',columns.sum(0),(state**2).sum(0))
            compare('A marginal',columns.sum(1),expected);count+=D*D
            if m<=6:
                h=np.zeros(D)
                for y in range(D):
                    path=W*(X.w*W[:,y]*xi[y])[:,None]*a2[y]
                    path[0,y]=u[y];h+=((T@path)**2).sum(1)
                compare('history pinch',op.evaluate(op.poly(X,'history',angles),theta),h)
            for k in ['net','history','sparse1','sparse2']:
                Q=op_direct.law(X,theta,k,angles)
                if k.startswith('sparse'):
                    z,rho=op.sparse_poly(X,int(k[-1]),angles)
                    assert np.linalg.norm(np.sqrt(expected)-np.sqrt(Q))**2/2 <rho+1.e-11
                else:z=op.poly(X,k,angles)
                compare('single angle '+k,Q,op.evaluate(z,theta))
            eps=1.e-6;V,B=dy.seed(ax,b,[eps,-eps]);pred=[]
            for l,time in enumerate([eps,-eps]):
                al=np.array(angles);al[[0,2]]*=time/t
                Y=hm.Data(F,V[l],B[l])
                pred.append(op_direct.law(Y,theta*time/t,'net',tuple(al)))
            kb=(ax.weights(.01)*(U@b))@U
            compare('slope',2*((np.sqrt(pred[0])-np.sqrt(pred[1]))@b)/eps,4*(r@b)*(b@kb))
    for k,v in errors.items():assert v<(1.e-7 if k=='slope' else 1.e-11),(k,v)
    print('64 dense systems, m=1..8,',count,'joint probabilities')
    for k,v in errors.items():print(k,format(v,'.8g'))
if __name__=='__main__':check()
