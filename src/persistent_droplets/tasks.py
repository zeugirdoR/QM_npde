"""Test inputs and continuous losses. Fits never receive a law or a test point."""
import numpy as np
from scipy.special import betaln
from scipy.stats import qmc
from roots import Grid
from math import pi
SUITE=[('curve',2,4),('chain',4,3),('mixture',4,3),('joint',6,2)]
# The joint interaction has all proper marginals uniform.

def shapes(d):
    a=np.array([2,3,5,2,4,6][:d],float)
    b=np.array([6,4,2,5,3,2][:d],float)
    return a,b

def draw(law,g,N,rng):
    d=g.d
    X=rng.random((N,d))
    if law=='mixture':
        a,b=shapes(d); z=rng.random((N,1))<.57
        return rng.beta(np.where(z,a,b),np.where(z,b,a))
    rho=.8 if law=='chain' else .85
    u=X[:,1:] if law=='chain' else X[:,-1:]
    l=np.zeros_like(u);r=np.ones_like(u)
    for _ in range(50):
        z=(l+r)/2
        mask=z+rho*np.sin(2*pi*z)/(2*pi)<u
        l=np.where(mask,z,l); r=np.where(mask,r,z)
    v=(l+r)/2
    if law=='chain':X[:,1:]=(X[:,:1]+np.cumsum(v,axis=1))%1
    elif law=='curve':X[:,1]=(v[:,0]+.31*np.sin(2*pi*X[:,0]))%1
    elif law=='joint':X[:,-1]=(v[:,0]+X[:,:-1].sum(axis=1))%1
    else:raise ValueError(law)
    return X

def pdf(law,X):
    if law=='mixture':
        a,b=shapes(X.shape[1])
        def product(a,b):
            return np.exp(((a-1)*np.log(X)+(b-1)*np.log1p(-X)-betaln(a,b)).sum(axis=1))
        return .57*product(a,b)+.43*product(b,a)
    if law=='chain':return np.prod(1+.8*np.cos(2*pi*np.diff(X,axis=1)),axis=1)
    if law=='curve':return 1+.85*np.cos(2*pi*(X[:,1]-.31*np.sin(2*pi*X[:,0])))
    if law=='joint':return 1+.85*np.cos(2*pi*(X[:,-1]-X[:,:-1].sum(axis=1)))
    raise ValueError(law)

def quadrature(law,g,repeats=8,power=19):
    """a_i = integral_{cell i} sqrt(f(x)/vol_i) dx. Reuse across estimates."""
    assert g.m<=power
    result=[]
    for j in range(repeats):
        x=qmc.Sobol(g.d,scramble=True,seed=8871+j).random_base2(power)
        ids=g.labels(x)
        assert np.all(np.bincount(ids,minlength=g.M)==len(ids)//g.M)
        result.append(np.bincount(ids,weights=np.sqrt(pdf(law,x)),minlength=g.M)*np.sqrt(g.M)/len(x))
    return np.asarray(result)
