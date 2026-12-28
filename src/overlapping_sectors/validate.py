"""Checks in the full spectral product basis. No use of a low-rank approximation."""
import numpy as np
from scipy.linalg import expm
import sectors as st,model as m,sector_gates as gates,device
from roots import Grid
def dense(g,s,b,nonzero):
    C=np.stack([(np.arange(g.M)>>(j*g.bits))%(g.B) for j in range(g.d)],axis=1)
    F=np.exp(2j*np.pi*C@C.T/g.B)/np.sqrt(g.M)
    V=np.kron(F,F.conj());a=F@s
    z=F@st.direction(s,b)
    state=np.kron(a,a.conj());target=np.kron(z,a.conj())
    G=np.outer(target,state.conj())-np.outer(state,target.conj())
    P=(C[:,None,:]-C[None,:,:]).reshape((-1,g.d))%g.B
    W=1.-np.cos(2*np.pi*(P[:,None,:]-P[None,:,:])/g.B).mean(2)
    if nonzero:
        mask=np.kron(np.arange(g.M)>0,np.arange(g.M)>0)
        W*=np.outer(mask,mask)
    K=G*W
    slopes=.5*np.sum(W*abs(G)**2)
    idx=np.ravel_multi_index(P.T,(g.B,)*g.d)
    net=(abs(K)>1.e-11)
    np.fill_diagonal(net,False)
    assert np.max(abs(K[idx[:,None]==idx]))<1.e-12
    return V.conj().T@K@V,slopes,len(np.unique(idx[net.any(1)]))
def main():
    rng=np.random.default_rng(17350344)
    err=[];slope=[];Terror=[];participation=[];law=[];order=[];records=[];checks=[]
    for g in (Grid(1,2),Grid(3,1),Grid(2,2)):
        for j in range(4):
            x=rng.uniform(.1,1,g.M);s=x/np.linalg.norm(x)
            b=np.sqrt(rng.dirichlet(np.ones(g.M)))
            for nz in (False,True):
                f=st.learn(g,s,b,nz).build(s)
                K,sl,nactive=dense(g,s,b,nz)
                A=sum(t*np.kron(np.outer(p,q)-np.outer(q,p),np.outer(r,r)) for p,q,r,t in zip(f.p,f.q,f.r,f.c))
                participation.append(nactive)
                err.append(abs(K-A).max())
                def eval(t):return st.score(f.law(t),b)
                step=1.e-5
                slope.append(abs((eval(step)-eval(-step))/(2*step)+sl))
                ss=np.kron(s,s)
                T=(expm(.4*K)@ss).reshape(g.M,g.M);T-=2*np.outer(T@f.d,f.d)
                X,Y=f.factors(.4,order='exact')
                Terror.append(abs(X.T@Y-T).max())
                law.append(max(abs(m.fold(g,T)-f.law(.4,order='exact'))))
                diff=[]
                for n in [1,2,4]:
                    a,c=f.factors(.4,n);diff.append(np.linalg.norm(a.T@c-T))
                records.append(diff)
                order.append(abs(f.law(.4,order='forward')-f.law(.4,order='reverse')).sum()/2)
                if j==0:
                    code=gates.compile(g,s,f.planes(.4));p,state=device.simulate(code)
                    assert max(state)<g.M**2
                    q=np.bincount(gates.decode(g,np.arange(len(p))),weights=p,minlength=g.M)
                    checks.append(abs(q-f.law(.4)).max())
    print(len(err),'projected spectral vs translated generator, max error',max(err))
    print('active sectors by grid',np.array(participation).reshape(3,-1))
    print('max derivative, exact amplitude, folded probability differences',max(slope),max(Terror),max(law))
    print('max symmetric-product state errors at strength .4 and 1/2/4 slices',np.max(records,axis=0))
    print('max ordering TV',max(order),'QASM learned direct',len(checks),max(checks))
    assert max(err+Terror+slope+law+checks)<1.e-9 and max(order)>.001
if __name__=='__main__':main()
