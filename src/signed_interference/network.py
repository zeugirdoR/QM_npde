"""Growing exchange network and controls. Row 0 is the hub, rows 1..2d are leaves."""
from dataclasses import dataclass
from functools import cached_property
import numpy as np
from roots import Grid
import turns,model

def normalize(z):
    return z/np.linalg.norm(z,axis=-1,keepdims=True)
def law(p):
    if p.min() < -1.e-10 or np.max(abs(p.sum(-1)-1))>1.e-9:raise ArithmeticError('invalid law')
    p=np.maximum(p,0.)
    return p/p.sum(-1,keepdims=True)
def directions(g,plan):
    # Each unreliable non-DC mode is counted for every coordinate it involves.
    mask=(np.arange(g.M)[None,:]>>(g.bits*np.arange(g.d)[:,None]))&(g.B-1)
    u=turns.walsh((mask!=0)*plan.wp*turns.walsh(plan.s))
    v=turns.fourier(g,(mask!=0)*plan.fq*turns.fourier(g,plan.s),True)
    assert np.max(abs(v.imag))<1.e-12
    return np.stack([u,v.real],axis=1).reshape(2*g.d,-1)
def from_source(g,src):
    plan=turns.Features(g,src).build(1.)
    Z=directions(g,plan)
    return Network(g,np.vstack([plan.s,normalize(plan.s-Z)])),plan
def fit(X,bits):
    X=np.asarray(X,float)
    if X.ndim!=2 or len(X)<16 or X.shape[1]<1 or bits<1:raise ValueError('Use >=16 rows and positive d and bits.')
    g=Grid(X.shape[1],bits)
    return from_source(g,turns.source(g,X))[0]
def angles(d,a,b):
    return np.tile([a/d,b/d],d)
def gram_update(G,t):
    """Single schedule or a batch of schedules, including signed angles."""
    t=np.atleast_2d(t);n,L=t.shape
    assert G.shape==(L+1,L+1)
    C=np.zeros((n,L+1,L+1),complex);C[:,0,0]=1.
    for j in range(1,L+1):
        a=t[:,j-1];c=np.cos(a);s=np.sin(a)
        M=C[:,:j,:j];v=M@G[:j,j]
        C[:,:j,j]=1j*(c*s)[:,None]*v;C[:,j,:j]=C[:,:j,j].conj()
        M*=c[:,None,None]**2;C[:,j,j]=s*s
    return C
def factor(X,t):
    F=X[0,:,None].astype(complex)
    for x,a in zip(X[1:],t,strict=True):
        c=np.cos(a);s=np.sin(a);v=x@F
        h=1.-np.vdot(v,v).real
        if h < -1.e-10:raise ArithmeticError('negative residual mass')
        F=np.column_stack((c*F-1j*s*np.outer(x,v),s*np.sqrt(max(0.,h))*x))
    return F
def trajectory(X,t,rng):
    """Sample every register exactly, measuring a spent leaf in the address basis."""
    v=X[0].astype(complex);labels=[]
    for x,a in zip(X[1:],t,strict=True):
        c=np.cos(a);s=np.sin(a)
        p=c*c*x*x+s*s*abs(v)**2+2*c*s*x*(np.conj(v@x)*v).imag
        y=rng.choice(len(x),p=law(p));labels.append(y)
        v=(c*x[y]*v-1j*s*v[y]*x)/np.sqrt(p[y])
    return [rng.choice(len(v),p=law(abs(v)**2)),*labels]
def random_weights(t):
    t=np.atleast_2d(t);w=np.ones((len(t),t.shape[1]+1))
    u=np.sin(t)**2
    w[:,1:]=u;w[:,:-1]*=np.cumprod((1-u)[:,::-1],axis=1)[:,::-1]
    return w
def phase_coeff(G,t):
    t=np.atleast_2d(t);z=np.zeros((len(t),len(G)),complex);z[:,0]=1
    for j in range(1,len(G)):z[:,j]=np.expm1(-1j*t[:,j-1])*(z[:,:j]@G[:j,j])
    return z
def baryweights(d,a,b):
    # L2 pool in signed-root space, or probability space.
    a,b=np.broadcast_arrays(np.atleast_1d(a),np.atleast_1d(b))
    return np.column_stack((1-a-b,np.tile(np.stack([a,b],1)/d,(1,d))))
@dataclass
class Network:
    g:Grid
    X:np.ndarray
    @cached_property
    def G(self):return self.X@self.X.T
    def pulse(self,a,b):return angles(self.g.d,a,b)
    def coherent(self,a,b):
        C=gram_update(self.G,self.pulse(a,b))[0].real
        return law(np.einsum('ij,ij->j',self.X,C@self.X))
    def dephased(self,a,b):
        return law(random_weights(self.pulse(a,b))[0]@(self.X**2))
    def phase(self,a,b):
        z=self.X[0].astype(complex)
        for x,t in zip(self.X[1:],self.pulse(a,b),strict=True):z+=np.expm1(-1j*t)*(x@z)*x
        return law(abs(z)**2)
    def pool(self,a,b,root=True):
        w=baryweights(self.g.d,a,b)[0]
        return normalize(w@self.X)**2 if root else law(w@(self.X**2))
    def reverse(self,a,b):
        return Network(self.g,np.vstack((self.X[0],self.X[:0:-1]))).coherent(b,a)
    def query(self,Q,q):return model.query(self.g,q,Q)
    def write(self,path,a,b,dephased=False):
        import network_gate
        return network_gate.write(path,self.X,self.pulse(a,b),dephased=dephased)
