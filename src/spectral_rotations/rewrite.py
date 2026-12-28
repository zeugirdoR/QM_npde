"""Repeated, noncommuting memory writes. All data-dependent quantities are fitted offline."""
from functools import lru_cache
from dataclasses import dataclass
import numpy as np
from scipy.linalg import hadamard
from scipy.fft import rfftn,irfftn
import turns as tr,model
from roots import Grid
from itertools import product

@lru_cache(None)
def had(n):return hadamard(n,dtype=float)/np.sqrt(n)
def W(x):
    D=x.shape[-1];b=1<<((D.bit_length()-1)//2)
    return (had(D//b)@x.reshape(-1,D//b,b)@had(b)).reshape(x.shape)
@lru_cache(None)
def shear(g,i):
    k=np.arange(g.M)
    return k^(((k>>(((i+1)%g.d+1)*g.bits-1))&1)<<(g.bits*i))
def forward(g,x,frame,i):
    if frame=='W':return W(x)
    y=np.take(x,shear(g,i),axis=-1) if frame=='S' else x
    return tr.fourier(g,y)
def proj(g,x,step):
    name,mask,i,axis,a=step
    if not np.any(mask):return np.zeros_like(x)
    if name=='W':return W(W(x)*mask)
    if name=='S':x=np.take(x,shear(g,i),axis=-1)
    shape=(g.B,)*g.d;axes=tuple(range(1,g.d+1))
    fx=rfftn(x.reshape((-1,)+shape),axes=axes)
    fx*=mask.reshape(shape)[...,:g.B//2+1]
    z=irfftn(fx,s=shape,axes=axes,overwrite_x=True).reshape(x.shape)
    return np.take(z,shear(g,i),axis=-1) if name=='S' else z

def flags(g,roots,frame,i,kappa=1.):
    E,V=tr.diagnostics(forward(g,roots,frame,i))
    if frame!='W':
        ids=partners(g);E=(E+E[ids])/2;V=(V+V[ids])/2
    return (E<=kappa*V)&(V>1e-22)
partners=lru_cache(None)(tr.partner)
def touched(g,i):
    return ((np.arange(g.M)>>(g.bits*i))&(g.B-1))!=0
@lru_cache(None)
def action(d,i,axis):
    y=np.arange(1<<d);j=(i+1)%d
    flip=(1<<i)|((axis=='X')<<j)
    sign=1.-2*((y>>i)&1)
    if axis=='Z':sign*=1.-2*((y>>j)&1)
    return y^flip,sign

def propagate(g,s,specs,sparse=True):
    """Exact real amplitudes. Keep only the memory words reached so far."""
    ids=np.array([0]);x=s[None,:]
    if not sparse:
        ids=np.arange(1<<g.d);x=np.zeros((len(ids),g.M));x[0]=s
    for step in specs:
        name,mask,i,axis,a=step
        if a==0 or not np.any(mask):continue
        y=proj(g,x,step);flip,sign=action(g.d,i,axis)
        new=flip[ids]
        u=x+(np.cos(a)-1.)*y
        v=(np.sin(a)*sign[ids,None])*y
        if len(ids)==1<<g.d:
            u[new]+=v;x=u
        else:
            ix=np.union1d(ids,new)
            x=np.zeros((len(ix),g.M));x[np.searchsorted(ix,ids)]=u;x[np.searchsorted(ix,new)]+=v
            ids=ix
    return ids,x
def law(g,s,specs):
    _,x=propagate(g,s,specs)
    q=np.einsum('ij,ij->j',x,x)
    assert abs(q.sum()-1)<1e-10
    return q
def reflect(g,s,specs):
    """Bernstein coefficients for the full dephased law. Group paths by number of W and other reflections."""
    specs=[z for z in specs if np.any(z[1])]
    n=sum(z[0]=='W' for z in specs)
    table=np.zeros(((n+1)*(len(specs)-n+1),g.M));stride=len(specs)-n+1
    def grow(x,h,start):
        for j in range(start,len(specs)):
            if len(x)>=64:
                for k in range(0,len(x),32):grow(x[k:k+32],h[k:k+32],j)
                return
            step=specs[j];z=x-2*proj(g,x,step)
            h=np.r_[h,h+(stride if step[0]=='W' else 1)]
            x=np.concatenate((x,z))
        for label,y in zip(h,x):table[label]+=y*y
    grow(s[None,:],np.zeros(1,dtype=int),0)
    return table.reshape(n+1,stride,g.M)
def combine(table,a,b):
    def weights(n,t):
        p=np.sin(t/2)**2;k=np.arange(n)
        return p**k*(1-p)**(n-1-k)
    f=np.outer(weights(len(table),a),weights(table.shape[1],b))
    q=f.ravel()@table.reshape(-1,table.shape[-1])
    assert abs(q.sum()-1)<1e-10
    return q
def shrink(g,s,specs):
    z=s
    for step in specs:
        if step[4]!=0:z=z-step[4]*proj(g,z,step)
    return z*z/(z@z)
@dataclass
class Fitted:
    g:Grid
    s:np.ndarray
    wm:list
    fm:list
    frame:str='S'
    def specs(self,a,b,rounds=None,axis='interact',reverse=False):
        d=self.g.d
        L=d if rounds is None else rounds
        if L<1 or L!=int(L):raise ValueError('Use a positive number of pairs')
        out=[]
        for k in range(int(L)):
            i=k%d
            x,z=('X','Z') if axis=='interact' else ('I','I')
            out += [('W',self.wm[i],i,x,a),(self.frame,self.fm[i],i,z,b)]
        return out[::-1] if reverse else out
    def exact(self,a,b,**kw):return law(self.g,self.s,self.specs(a,b,**kw))
    def dephased(self,a,b,**kw):return combine(reflect(self.g,self.s,self.specs(a,b,**kw)),a,b)
    def circuit(self,a,b,dephase=False,**kw):
        import rewrite_gate
        return rewrite_gate.compile_circuit(self.g,self.s**2,self.specs(a,b,**kw),dephase)[0]
    def query(self,q,X):return model.query(self.g,q,np.asarray(X,float))
    def from_counts(self,counts):
        v=np.zeros(self.g.M)
        for word,n in counts.items():
            i=int(word.replace(' ',''),2) if isinstance(word,str) else int(word)
            if i<0 or i>=len(v) or int(n)!=n or n<0:raise ValueError('Invalid count')
            v[i]+=n
        if v.sum()==0:raise ValueError('Empty histogram')
        return v/v.sum()
def fit_source(g,source,frame='S'):
    s=np.sqrt(source[2]);u=np.vstack((s,source[3]))
    wp=flags(g,u,'W',0)
    w=[wp&touched(g,i) for i in range(g.d)]
    f=[flags(g,u,frame,i)&touched(g,i) for i in range(g.d)]
    return Fitted(g,s,w,f,frame)
def learn(X,bits,frame='S'):
    X=np.asarray(X,float)
    if X.ndim!=2 or X.shape[1]<2 or len(X)<16 or int(bits)!=bits or bits<1 or frame not in ('S','F'):
        raise ValueError('Use [0,1) observations, at least 16 rows, d>=2, and integral positive resolution.')
    g=Grid(X.shape[1],int(bits))
    return fit_source(g,tr.source(g,X),frame)
