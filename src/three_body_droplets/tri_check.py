"""Independent dense checks of the connected three-register Hellinger pulse.

Small grids only. The first array axis is register A. Each register's first
coordinate is its least significant base-B digit. No fitted estimator code is used.
"""
from itertools import combinations
from functools import reduce
import numpy as np
from scipy.linalg import expm
from roots import Grid

EPS=1.e-6
def unit(v):
    v=np.asarray(v,float)
    return v/np.linalg.norm(v)

def tensor(ops):return reduce(np.kron,ops)
def one(ops,i,y):return tensor([y if k==i else x for k,x in enumerate(ops)])
def tr_arm(X,i,D):
    return np.trace(X.reshape((D,)*6),axis1=i,axis2=3+i).reshape((D*D,D*D))
def connected(X,D):
    Y=X.copy()
    for i in range(3):
        v=tr_arm(Y,i,D)
        z=np.kron(np.eye(D)/D,v).reshape((D,)*6)
        Y-=np.moveaxis(z,(0,3),(i,3+i)).reshape(Y.shape)
    return Y

def coords(g):
    return (np.arange(g.M)[:,None]//g.B**np.arange(g.d))%g.B

def frames(g):
    # Explicit permutation matrices with a column for each input address.
    D=g.M;eye=np.eye(D);X=coords(g)
    yield [eye]*3,1.
    for i,j in combinations(range(3),2):
        for a in range(g.d):
            for t in [-1,1]:
                dest=X.copy();dest[:,a]=(dest[:,a]+t)%g.B
                T=eye[:,dest@g.B**np.arange(g.d)]
                ops=[eye]*3;ops[i]=T;ops[j]=T.T
                yield ops,-1/(6*g.d)

def spectral(g):
    D=g.M;X=coords(g)
    F=np.exp(2j*np.pi*(X@X.T)/g.B)/np.sqrt(D)
    U=tensor([F]*3)
    k=X[np.stack(np.unravel_index(np.arange(D**3),(D,)*3),axis=1)]
    W=np.ones((D**3,D**3))
    for i,j in combinations(range(3),2):
        u=k[:,i]-k[:,j]
        W-=np.cos(2*np.pi*(u[:,None,:]-u[None,:,:])/g.B).mean(-1)/3
    W[np.abs(W)<1.e-12]=0.
    assert W.min()>=0
    return U,W

def cut(y,D):
    return [np.moveaxis(y.reshape((D,)*3),i,0).reshape(D,-1) for i in range(3)]
def marg(y,D):
    return np.stack([(abs(c)**2).sum(1) for c in cut(y,D)])
def loss(y,b):
    q=marg(y,len(b)).mean(0)
    return 3*(1-b@np.sqrt((1-EPS)*q+EPS/len(b)))
def score_root(s,b):
    return (1-EPS)*s*b/np.sqrt((1-EPS)*s*s+EPS/len(s))
def matrices(g,s,b):
    D=g.M;P=np.outer(s,s)
    Q=P-np.eye(D)/D;w=score_root(s,b);L=np.outer(w,s)-np.outer(s,w)
    G=sum(one([P]*3,i,L) for i in range(3))
    Z=sum(one([Q]*3,i,L) for i in range(3))
    parts=[];local=[]
    for ops,wt in frames(g):
        blocks=[u@Q@u.T for u in ops]
        for i in range(3):
            R=wt*ops[i]@L@ops[i].T
            parts.append(one(blocks,i,R))
            f=np.prod([s@blocks[k]@s for k in range(3) if k!=i])
            local.append((i,f*R))
    return G,Z,parts,local
def ordered(parts,y,t,r=1):
    # Dense exponentials of the rank-two-on-one-arm product generators.
    gates=[expm((t/(2*r))*x) for x in parts]
    for _ in range(r):
        for v in gates+gates[::-1]:y=v@y
    return y
def independent(local,s,t):
    # Replace both control operators by their expectations in the initial state.
    x=[s.copy() for _ in range(3)]
    for i,A in local+local[::-1]:x[i]=expm((t/2)*A)@x[i]
    return tensor(x)
def same_shift_span(g,s,b):
    D=g.M;X=coords(g);cols=[]
    for h in X:
        z=((X-h)%g.B)@g.B**np.arange(g.d)
        u,v=s[z],b[z]
        cols.append(tensor([u]*3))
        cols.extend(one([u]*3,i,v) for i in range(3))
    U,S,_=np.linalg.svd(np.stack(cols,1),full_matrices=False)
    return U[:,S>1.e-11]
def derivative_check():
    rng=np.random.default_rng(3557379)
    errors=[]
    for g in [Grid(1,1),Grid(1,2),Grid(2,1)]:
        D=g.M;N=D**3;U,W=spectral(g)
        ft=lambda X:U@X@U.conj().T
        mask=lambda X:U.conj().T@(W*ft(X))@U
        def norm2(Y):
            V=ft(Y)
            assert np.max(abs(V[W==0]))<1.e-10
            return np.sum(abs(V[W>0])**2/W[W>0])
        for j in range(6):
            s,b=unit(.1+rng.random(D)),unit(.1+rng.random(D))
            y=tensor([s]*3)
            G,Z,parts,loc=matrices(g,s,b);K=sum(parts)
            # An arbitrary skew-Hermitian direction includes lower-body terms.
            H=rng.normal(size=(N,N))+1j*rng.normal(size=(N,N))
            H=H-H.conj().T;H/=np.linalg.norm(H)
            dr=lambda A:-.5*np.vdot(G,A).real
            def fd(A):
                delta=1.e-5
                return (loss(expm(delta*A)@y,b)-loss(expm(-delta*A)@y,b))/(2*delta)
            obj=lambda A:dr(A)+.25*norm2(A)
            V=mask(connected(H,D))
            err=[abs(Z-connected(G,D)).max(),abs(K-mask(Z)).max(),
                 max(abs(tr_arm(K,i,D)).max() for i in range(3)),
                 abs(fd(H)-dr(H)),abs(fd(K)-dr(K)),
                 abs(obj(K+V)-obj(K)-.25*norm2(V)),
                 abs(dr(K)+.5*norm2(K))]
            assert dr(K)<1.e-12 and max(err)<1.e-8
            errors.append(err)
    print(len(errors),'dense checks for D=2 and D=4, including arbitrary complex directions')
    print('Max errors for connected projection, Fourier mask, partial traces, arbitrary and learned slope, quadratic optimum, descent identity')
    print(np.max(errors,0))

def diagnostic():
    g=Grid(2,1);D=g.M;s=unit([7,2,5,1]);b=unit([2,4,1,8])
    x=tensor([s]*3);G,Z,parts,local=matrices(g,s,b);K=sum(parts)
    R=same_shift_span(g,s,b)
    print('Binary 2D example, input law',s*s,'target',b*b)
    print('Initial masked score and slope',loss(x,b),-.5*np.vdot(G,K).real)
    print('Generator Frobenius norm',np.linalg.norm(K),'commutator of first two pulses',np.linalg.norm(parts[0]@parts[1]-parts[1]@parts[0]))
    print('Simultaneous-shift span dimension',R.shape[1])
    for t in [1.,.375]:
        exact=expm(t*K)@x
        y=ordered(parts,x,t)
        err=[np.linalg.norm(ordered(parts,x,t,r)-exact) for r in [1,2,4,8]]
        assert err[3]<err[0]/40
        q=marg(y,D);sv=np.array([np.linalg.svd(c,compute_uv=False) for c in cut(y,D)])
        purity=(sv**4).sum(1)
        assert purity.max()<1.-1.e-9 and abs(np.sum(q)-3)<1.e-11
        qf=marg(independent(local,s,t),D)
        print('time',t,'continuous and circuit scores',loss(exact,b),loss(y,b))
        print('State errors at 1,2,4,8 slices',np.array(err))
        print('Marginals',q)
        print('Average',q.mean(0),'purities',purity)
        print('Ranks at 1e-10',(sv>1.e-10).sum(1),'smallest cut purity loss',1-purity.max())
        print('State residual outside simultaneous-shift span',np.linalg.norm(y-R@(R.T@y)))
        print('Frozen scalar controls average',qf.mean(0),'TV',abs(q.mean(0)-qf.mean(0)).sum()/2)
        print('One slice vs continuous TV',abs(q.mean(0)-marg(exact,D).mean(0)).sum()/2)
if __name__=='__main__':
    np.set_printoptions(precision=11,linewidth=150)
    derivative_check()
    diagnostic()
