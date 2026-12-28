"""Single-split Hellinger lower bounds. No circuit model enters this calculation."""
import numpy as np
from scipy.optimize import linprog
from scipy.stats import binom
from math import pi, sqrt, cos, sin, ceil, log
from scipy.fft import dct

def probabilities(n,angles):
    return binom.pmf(np.arange(n+1)[None,:],n,np.sin(angles[:,None])**2)
def loss(angles,decisions):
    return sqrt(2.)*np.sin(abs(angles[:,None]-decisions[None,:])/2.)

def solve(n,L):
    theta=np.linspace(0,pi/2,L)
    likelihood=probabilities(n,theta)
    cost=loss(theta,theta)
    risk=(likelihood[:,:,None]*cost[:,None,:]).reshape(L,-1)
    Aeq=np.kron(np.eye(n+1),np.ones((1,L)))
    ans=linprog(np.r_[np.zeros((n+1)*L),1.],
        A_ub=np.column_stack((risk,-np.ones(L))),b_ub=np.zeros(L),
        A_eq=np.column_stack((Aeq,np.zeros(n+1))),b_eq=np.ones(n+1),
        bounds=(0,None),method='highs',options={'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9})
    if not ans.success:raise RuntimeError(ans.message)
    # Evaluate valid primal and dual strategies independently of the reported objective.
    policy=np.maximum(ans.x[:-1].reshape(n+1,L),0.);policy/=policy.sum(axis=1,keepdims=True)
    weights=np.maximum(-ans.ineqlin.marginals,0.);weights/=weights.sum()
    lower=float((likelihood.T@(weights[:,None]*cost)).min(axis=1).sum())
    upper_grid=float(np.max(risk@policy.ravel()))
    assert -1.e-10<=upper_grid-lower<=2.e-7,(upper_grid,lower)
    # Verify the same strategy on a finer truth mesh, then add its uniform continuity allowance.
    Lcheck=8193;fine=np.linspace(0,pi/2,Lcheck)
    pr=probabilities(n,fine);dist=loss(fine,theta)
    curve=(pr@policy*dist).sum(axis=1)
    allowance=(sqrt(n)+1/sqrt(2))*pi/(4*(Lcheck-1))
    upper=float(curve.max())+allowance
    counts=np.arcsin(np.sqrt((np.arange(n+1)+.5)/(n+1)))
    classical=float(np.max((pr*loss(fine,counts)).sum(axis=1)))
    assert upper>=lower-1e-10
    return lower,upper_grid-lower,float(curve.max()),upper,classical

def compile_check(m,epsilon):
    # Extreme response tables for four different artificial yes/no readouts.
    k=np.arange(m+1);rng=np.random.default_rng(283100+m)
    b=np.stack([k>m//2,k%2,rng.random(m+1),np.cos(.17*k)**2],axis=1)
    t=np.pi*(np.arange(m+1)+.5)/(m+1)
    probs=probabilities(m,t/2)@b
    a=dct(probs,axis=0,type=2)/(m+1);a[0]*=.5
    r=np.arange(1,m+1)
    slack=np.max(np.abs(a[1:])-2*np.exp(-r[:,None]**2/(2*m)))
    assert slack<1.e-11
    degree=min(m,ceil(sqrt(2*m*log(2*m/epsilon))))
    tail=float(abs(a[degree+1:]).sum(axis=0).max())
    assert tail<epsilon
    return degree,tail

def run():
    print('n mesh    dual_lower      grid_gap   fine_mesh_max   continuous_upper  half_count_fine_max')
    for n,L in [(1,65),(4,65),(16,65),(32,65),(16,129)]:
        vals=solve(n,L)
        print('%d %d    %.10f    %.3e    %.10f    %.10f    %.10f'%(n,L,*vals),flush=True)
    print('m, sufficient polynomial degree at epsilon=1e-4, largest measured absolute tail')
    for m in (64,128,256,512,1024):
        d,tail=compile_check(m,.0001)
        print(m,d,'%.3g'%tail)
if __name__=='__main__':run()
