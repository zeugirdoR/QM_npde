"""Fresh-copy experiment. Verify the two-site exchange and the damped filter.
The matrix diagonalization below accelerates the classical simulation only.
No orientation is used by the physical interaction or the pulse timings.
"""
import numpy as np
from scipy.linalg import expm
def example(vals,angle,slack):
    R=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    T=R@np.diag(vals)@R.T
    rho=np.zeros((4,4))
    rho[0,0]=slack
    rho[1:3,1:3]=T
    rho[3,3]=1-slack-sum(vals)
    assert np.linalg.eigvalsh(rho)[0]>-1.e-13
    return T,slack,rho

def direct(rho,delta):
    d=2
    D=d+2
    H=np.zeros((d*D,d*D))
    for i in range(d):
        H[D*i,D*i]=-1
        for j in range(d):
            H[D*i+1+j,D*j+1+i]=2
    M=expm(-1j*delta*H)@np.kron(np.eye(d),rho)
    return np.einsum('abcb->ac',M.reshape(d,D,d,D))

def filter_test(T,s,eta,n):
    # The dev of a diagonal matrix in the eigenbasis is subtraction of its mean.
    lam=np.linalg.eigvalsh(T)
    b=2*lam-s
    L=int(np.ceil(14/eta/.02))
    ts=(np.arange(L)+.5)*.02
    step=ts[:,None]/n
    w=(1+(np.cos(2*step)-1)*lam.sum()+np.expm1(1j*step)*s
         -1j*np.sin(2*step)*lam)
    vals=np.real(w**n)
    def dev(x):
        return x-x.mean(axis=-1,keepdims=True)
    def G(C):
        return np.exp(-.02*np.sum(dev(C)*(np.exp(-eta*ts)/ts)[:,None],axis=0))
    def rel(x,y):
        return np.linalg.norm(x-y)/np.linalg.norm(y)
    clean=G(np.cos(ts[:,None]*b))
    actual=G(vals)
    damped=np.exp(dev(.5*np.log(b**2+eta**2)))
    exact=np.exp(dev(np.log(abs(b))))
    assert rel(clean,damped)<1.e-5
    return rel(clean,damped),rel(actual,damped),rel(actual,exact),L
if __name__=='__main__':
    for vals,angle,s in [([0.,.25],.41,.75),([.55,.05],.91,.4)]:
        T,s,rho=example(vals,angle,s)
        B=2*T-s*np.eye(2)
        print('B eigenvalues',np.linalg.eigvalsh(B))
        print('n, operator error of path coherence at time 2')
        for n in [8,32,128,512,2048,8192]:
            u=2./n
            D=direct(rho,u)
            formula=(1+(np.cos(2*u)-1)*np.trace(T)+np.expm1(1j*u)*s)*np.eye(2)-1j*np.sin(2*u)*T
            assert np.allclose(D,formula,atol=1.e-14,rtol=0)
            print('%5d  %.7g'%(n,np.linalg.norm(np.linalg.matrix_power(D,n)-expm(-2j*B),2)))
        print('eta, n per path, pure quadrature error, vs damped, vs undamped, nodes')
        for eta,n in [(.1,2048),(.05,8192),(.025,32768),(.0125,131072)]:
            print('%.4f  %6d  %.7g  %.7g  %.7g  %d'%(eta,n,*filter_test(T,s,eta,n)))
