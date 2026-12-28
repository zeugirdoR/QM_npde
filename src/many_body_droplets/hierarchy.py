"""A growing permutation cycle, requiring growing copy order for black-box amplitudes."""
import numpy as np
import many

def order(g):
    return 1+g.d//2

def terms(p,k,L):
    if L<2 or int(L)!=L:raise ValueError('cycle length >=2')
    x=np.sqrt(p.reshape(-1,1<<k).T)
    rho=x@x.T
    h=np.linalg.matrix_power(rho,L-1)@x
    mu=float((h*x).sum())
    G=h-mu*x
    return many.product(p,k)-p,(x*G).T.ravel(),G.T.ravel(),mu

def law(p,k,L,u,sg=1,record='none'):
    b,c=many.coeff(u,sg,record)
    if c==0:return many.normalize((1-b)*p+b*many.product(p,k))
    a,f,_,_=terms(p,k,L)
    return many.normalize(p+b*a+c*f)
def classical(p,k,L,eta,beta):
    a,f,T,_=terms(p,k,L)
    z=np.sqrt(p)+eta*T
    return (1-beta)*z*z/(z@z)+beta*(p+a)
def program(f,u,sg=1,record='none',L=None,compact=True):
    import cycle_gate
    L=order(f.g) if L is None else L
    many.coeff(u,sg,record)
    return cycle_gate.compile_qasm(f.p,f.k,np.arcsin(np.sqrt(u)),sg,record,order=L,compact=compact)
