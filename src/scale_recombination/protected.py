"""One independent implementation of the literal recombiner, reduced forward,
and staggered exact-convolution model. Matrices are pure-state amplitudes."""
import numpy as np
import overlap as o,router_gates as gates
from roots import Grid

def schedule(D,mode='AB',strength=1.):
    reach=np.zeros(D,bool);reach[0]=True
    for key,t in o.sequence(mode,D.bit_length()-1):
        p=o.perm(D,key);reach=reach|reach[p]
        yield p,t*strength,reach

def step(M,p,theta,allowed):
    _,b=o.ab(theta);Y=M.copy()
    Z=M[np.ix_(p,p)]-M
    Y[allowed]+=b*Z[allowed]
    return Y

def echo(M,mode='AB',strength=1.,literal=True,forward_only=False):
    D=len(M);off=~np.eye(D,dtype=bool)
    S=list(schedule(D,mode,strength))
    for p,t,R in S:
        active=off if literal else off&~(R[:,None]|R)
        M=step(M,p,t,active)
    if literal and not forward_only:
        for p,t,R in S[::-1]:M=step(M,p,-t,off&(R[:,None]|R))
    return M

def pos(g,s,mode='AB',strength=1.,reflect=False,literal=True,forward_only=False):
    shp=(g.B,)*g.d
    v=np.fft.ifftn(s.reshape(shp),norm='ortho').ravel()
    M=echo(np.outer(v,v),mode,strength,literal,forward_only)
    if reflect:M=o.reflect(M,v)
    W=np.fft.fftn(M.reshape(shp*2),norm='ortho').reshape(g.M,g.M)
    d=gates.router_vector(s)
    return W-2*np.outer(W@d,d)

def fold(g,T):
    idx=gates.decode(g,np.arange(g.M**2))
    return np.bincount(idx,weights=abs(T.T.ravel())**2,minlength=g.M)

def factors(v,mode='AB',strength=1.,reflect=False):
    """Return U,C,h such that M=U C U.T+diag(h). Never build D² arrays here.
    A sum of masked raw prefix increments is used, allowing arbitrary AB depth.
    """
    D=len(v);seq=o.sequence(mode,D.bit_length()-1)
    if any(p not in ('A','B') for p,t in seq):raise ValueError('Use the multiscale evaluator')
    terms=[v];weights=[1.+0j];old={0:1.+0j}
    for k,(perm,t,R) in enumerate(schedule(D,mode,strength)):
        key=seq[k][0];a,b=o.ab(t);new={}
        for r,x in old.items():
            u=(r+(1 if key=='A' else -1)*(1-2*(r%2)))%D
            new[r]=new.get(r,0j)+a*x;new[u]=new.get(u,0j)+b*x
        for r,x in new.items():
            y=x-old.get(r,0)
            if y==0:continue
            w=np.empty_like(v);w[o.shift(D,r)]=v;w[R]=0
            terms.append(w);weights.append(y)
        old=new
    # The support of a matching preserves equality. Repair the diagonal just once.
    V=np.stack(terms,1);z=np.array(weights)
    h=v**2-(V**2)@z
    if not reflect:return V,np.diag(z),h
    W=V-2*np.outer(v,v.conj()@V)
    u=h*v.conj()
    U=np.column_stack((W,v,u));C=np.diag(np.r_[z,4*np.vdot(v,u),0j])
    C[-1,-2]=C[-2,-1]=-2
    return U,C,h

def law(g,s,mode='AB',strength=1.,reflect=False,route=True):
    """Return all probabilities of the coordinatewise sum of the two outcomes."""
    N = g.M
    dims = (g.B,) * g.d
    axes = tuple(range(-g.d, 0))
    s = np.asarray(s).reshape(-1)
    if not np.isrealobj(s) or s.size != N or not abs(np.dot(s, s) - 1) < 1e-9:
        raise ValueError("Expected a real unit vector with one amplitude per cell.")
    s = s.astype(float, copy=False)

    def fft(x):
        return np.fft.fftn(x.reshape((-1,) + dims), axes=axes).reshape(x.shape)

    def inverse(x):
        return np.fft.ifftn(x.reshape(dims)).ravel()

    v = np.fft.ifftn(s.reshape(dims), norm='ortho').ravel()
    U, C, h = factors(v,mode,strength,reflect)
    # W[a,b] = sum_i A[i,a] B[i,b] + t[a+b]. No conjugation on B.
    B = fft(U.T) / np.sqrt(N)
    A = C.T @ B
    t = fft(h) / N
    if route:
        d = s.copy()
        d[0] += 1 if s[0] >= 0 else -1
        d /= np.linalg.norm(d)
        # W d includes a convolution with d(-x). d is real.
        wd = (B @ d) @ A + inverse(fft(t) * fft(d).conj())
        A = np.vstack((A, -2 * wd))
        B = np.vstack((B, d))

    # For fixed x=a+b, t[x] is constant on the entire sum. Interference
    # with the low-rank component gives a single sum of convolutions.
    total = inverse((fft(A) * fft(B)).sum(axis=0))
    q = N * abs(t)**2 + 2 * (t.conj() * total).real
    # Pairwise products give the low-rank squared norm. Only one triangle
    # is needed. Accumulate in Fourier space before the final inverse FFT.
    acc = np.zeros(N, complex)
    for i in range(len(A)):
        f = fft(A[:i+1] * A[i].conj()) * fft(B[:i+1] * B[i].conj())
        acc += 2 * f.sum(axis=0) - f[-1]
    q += inverse(acc).real
    if q.min() < -1e-9 or not abs(q.sum() - 1) < 1e-9:
        raise ArithmeticError("Convolution result does not normalize.")
    q = np.maximum(q, 0)
    return q / q.sum()


def test():
    rng=np.random.default_rng(826455);err=[];n=0
    for g in [Grid(3,1),Grid(2,2),Grid(2,3),Grid(4,2)]:
        for j in range(5):
            s=rng.normal(size=g.M)
            if j%2==0:s=abs(s)
            s/=np.linalg.norm(s)
            strength=1 if j<2 else rng.uniform(-2,2)
            Z=rng.normal(size=(g.M,g.M))+1j*rng.normal(size=(g.M,g.M))
            Z/=np.linalg.norm(Z)
            v=np.fft.ifftn(s.reshape((g.B,)*g.d),norm='ortho').ravel()
            for mode in ('base','AB','BA','weak','repeat','wide'):
                X=echo(Z,mode,strength,True);Y=echo(Z,mode,strength,False)
                err.extend([abs(X-Y).max(),abs(X[0]-Z[0]).max(),abs(X[:,0]-Z[:,0]).max()])
                for ref in [False,True]:
                    target=pos(g,s,mode,strength,ref)
                    via=pos(g,s,mode,strength,ref,False)
                    err.append(abs(target-via).max())
                    if mode=='wide':continue
                    direct=echo(np.outer(v,v),mode,strength,True)
                    if ref:direct=o.reflect(direct,v)
                    U,C,h=factors(v,mode,strength,ref)
                    err.append(abs(direct-U@C@U.T-np.diag(h)).max())
                    q=law(g,s,mode,strength,ref);r=fold(g,target)
                    err.extend([max(abs(q-r)),abs(q.sum()-1)])
                    n+=1
    print('120 arbitrary complex inputs, 240 position amplitudes,',n,'convolution laws. Largest absolute error',max(err))
    assert max(err)<1.e-10
if __name__=='__main__':test()
