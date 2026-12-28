"""Opposite-momentum pair scattering learned from the final Hellinger score."""
import numpy as np
from scipy.fft import fftn,ifftn
from scipy.linalg import schur
from functools import lru_cache
from itertools import combinations_with_replacement
import fast_control
from roots import Grid,validation_loss
EPS=1.e-6
STEPS=np.array([0.,1/64,1/16,1/4,1.,2.])
@lru_cache(None)
def bands(g):
    k=np.arange(g.M);r=np.zeros(g.M,int)
    for j in range(g.d):
        z=(k>>(g.bits*j))&(g.B-1)
        r=np.maximum(r,np.minimum(z,g.B-z))
    return np.searchsorted(np.r_[0,1<<np.arange(g.bits)],r)
def fwd(g,x):
    return ifftn(x.reshape((g.B,)*g.d),norm='ortho').ravel()
def back(g,x):
    return fftn(x.reshape((g.B,)*g.d),norm='ortho').ravel()
def val(p,h):
    return 1.-np.sqrt((1-EPS)*p+EPS/h.size)@np.sqrt(h)
def optimum(loss):
    return int(np.flatnonzero(loss<=np.min(loss)+1.e-13)[0])
def pilot(g,X,base='root'):
    """Select on training + validation. Return training pilot, refit, and validation distribution."""
    tr,va,n=g.split(X);h=va/va.sum()
    if base=='half':
        half=lambda n:(n+.5)/(n.sum()+.5*g.M)
        return half(tr),half(n),h
    keys=['fourier','cosine','empirical']+list(range(g.bits))
    train={k:fast_control._candidate(g,tr,k) for k in keys}
    key=min(keys,key=lambda k:validation_loss(train[k],va))
    p=train[key];q=fast_control._candidate(g,n,key)
    if base=='selector':return p,q,h
    assert base=='root'
    def roots(p,gains):
        sh=(g.B,)*g.d
        v=ifftn(np.sqrt(p).reshape(sh)).ravel()
        w=gains[:,bands(g)]*v
        r=fftn(w.reshape((-1,)+sh),axes=tuple(range(1,g.d+1))).real.reshape(-1,g.M)**2
        r/=r.sum(axis=1,keepdims=True)
        r[abs(r-p).sum(1)<=1.e-12]=p
        return r
    Y=np.vstack([p,roots(p,policies(g,tr))])
    err=1-np.sqrt(Y)@np.sqrt(h)
    j=int(np.flatnonzero(err<=err.min()+1.e-12)[0])
    return Y[j],(q if j==0 else roots(q,policies(g,n)[[j-1]])[0]),h
def tangent(g,s,h):
    v=fwd(g,s)
    w=(1.-EPS)*s*np.sqrt(h/((1.-EPS)*s*s+EPS/g.M))
    return abs(v)**2,(np.conj(fwd(g,w))*v).real
def planes(g,s,h):
    """Real orthogonal canonical planes for the skew cross-shell steepest descent."""
    a,z=tangent(g,s,h);keys=bands(g);R=[];A=[];Z=[];idx=[]
    for j in range(1,g.bits+1):
        ok=keys==j
        Y=np.column_stack([a[ok],z[ok]])
        q,t,r=np.linalg.svd(Y,full_matrices=False)
        for i in range(len(t)):
            if t[i]<=1.e-16:continue
            u=np.zeros_like(a);u[ok]=q[:,i]
            R.append(u);A.append(t[i]*r[i,0]);Z.append(t[i]*r[i,1]);idx.append(j)
    if not R:return [],0.
    K=np.outer(Z,A)-np.outer(A,Z)
    K[np.equal.outer(idx,idx)]=0.
    mag=np.linalg.norm(K)/np.sqrt(2.)
    if mag<1.e-14:return [],float(mag)
    C,T=schur(K/mag,output='real')
    basis=np.stack(R,axis=1)@T
    out=[];i=0
    while i+1<len(K):
        if abs(C[i,i+1])<=1.e-13:i+=1;continue
        out.append((basis[:,i],basis[:,i+1],float(C[i,i+1])))
        i+=2
    assert abs(sum(x*x for p,q,x in out)-1)<1.e-10
    return out,float(mag)
def rotation(P,step):return [(x,y,c*step) for x,y,c in P if c*step!=0.]
def change(a,rot):
    """Delta from exp(skew) in the pair amplitudes. Planes are orthogonal."""
    delta=np.zeros_like(a)
    for p,q,x in rot:
        ca=-2*np.sin(x/2)**2;si=np.sin(x);u=p@a;v=q@a
        delta+=p*(ca*u+si*v)+q*(ca*v-si*u)
    return delta
def kernel(g,s,rot):
    v=fwd(g,s);delta=change(abs(v)**2,rot)
    return back(g,delta)/np.sqrt(g.M)
def dense(g,s,rot):
    """D² reference, without the FFT readout simplification."""
    v=fwd(g,s);M=np.outer(v,v.conj());i=np.arange(g.M)
    for p,q,x in rot:
        y=M[i,i].copy();ca=np.cos(x)-1;si=np.sin(x)
        M[i,i]+=p*(ca*(p@y)+si*(q@y))+q*(ca*(q@y)-si*(p@y))
    sh=(g.B,)*g.d
    W=fftn(M.reshape(sh+sh),axes=tuple(range(g.d)),norm='ortho')
    W=ifftn(W,axes=tuple(range(g.d,2*g.d)),norm='ortho').reshape(g.M,g.M)
    d=s.copy();d[0]+=1;d/=np.linalg.norm(d)
    return W-2*np.outer(W@d,d)
def fold(g,T,plus=False):
    a=np.arange(g.M)[:,None];b=a.T;z=np.zeros((g.M,g.M),dtype=int)
    for k in range(g.d):
        i=k*g.bits
        z|=(((a>>i)+(1 if plus else -1)*(b>>i))&(g.B-1))<<i
    return np.bincount(z.ravel(),weights=abs(T.ravel())**2,minlength=g.M)
class Engine:
    """Exact probabilities. FFT work is O(D log D) for each evaluated angle."""
    def __init__(self,g,s):
        self.g=g;self.s=s;self.sh=(g.B,)*g.d
        self.v=fwd(g,s);self.a=abs(self.v)**2
        self.d=d=s.copy();d[0]+=1;d/=np.linalg.norm(d)
        self.hat=self.fft(d);self.sq=self.fft(d*d).conj()
    def fft(self,x):return fftn(x.reshape(self.sh)).ravel()
    def inv(self,x):return ifftn(x.reshape(self.sh)).ravel()
    def evaluate(self,rot,control=False):
        if not rot:return self.s*self.s
        delta=change(self.a,rot)
        if control:
            # Normalize a classical real update with the same linear response.
            y=self.s+back(self.g,delta*self.v).real
            return y*y/(y@y)
        s=self.s;t=self.fft(delta)/self.g.M
        r=self.inv(self.fft(t)*self.hat)
        q=s*s+self.g.M*abs(t)**2+2*s*(2*self.d[0]*r-t).real
        q+=4*self.inv(self.fft(abs(r)**2)*self.sq).real
        q-=4*(np.conj(t)*self.inv(self.fft(r)*self.hat.conj())).real
        if q.min()<-1.e-10 or abs(q.sum()-1)>1.e-9:raise ArithmeticError('Invalid output law')
        q=q.clip(min=0.);return q/q.sum()
def laws(g,s,P,control=False,backend=None,ratio=16,steps=STEPS):
    e=Engine(g,s) if backend is None else None
    out=[]
    for x in steps:
        rot=rotation(P,x)
        if not rot:u=s*s
        elif backend is None:u=e.evaluate(rot,control)
        else:
            import pair_gates as gates
            assert not control
            L=ratio*g.M;words=np.asarray(backend(gates.compile(g,s,rot),L))
            assert words.ndim==1 and words.size==L
            u=np.bincount(gates.decode(g,words),minlength=g.M)/L
        out.append(u)
    return np.stack(out)
def fit(g,X,backend=None,ratio=16,base='root',control=False):
    p,q,h=pilot(g,X,base);s=np.sqrt(p);P,mag=planes(g,s,h)
    if not P:return q,0
    j=optimum(val(laws(g,s,P,control,backend,ratio),h))
    if j==0:return q,0
    return laws(g,np.sqrt(q),P,control,backend,ratio,[STEPS[j]])[0],j
def query(g,p,Q):return g.M*p[g.labels(Q)]

def moments(g,n):
    p=n/n.sum()
    return ifftn(p.reshape((g.B,)*g.d),norm='forward').ravel()
def powers(g,n):
    """Return number of signed modes, empirical energy, unbiased variance, signal estimate."""
    N=n.sum()
    if N<=1:raise ValueError('Need at least two observations.')
    j=bands(g);m=np.bincount(j)[1:];E=np.bincount(j,weights=abs(moments(g,n))**2)[1:]
    V=(m-E)/(N-1.)
    return m,E,V,E-V

def gains(g,n,alpha=.5):
    m,E,V,S=powers(g,n)
    a=n.sum()/(n.sum()+alpha*g.M)
    z=np.divide(S,a*E,out=np.zeros_like(S),where=E>0.)
    return np.r_[1.,np.clip(z,0.,1.)]
def policies(g,n):
    """Finite library fixed before inspecting truth. Last choice is plug-in."""
    return np.array([[1.,*k] for k in combinations_with_replacement([1.,.5,0.],g.bits)]+[gains(g,n).tolist()])
