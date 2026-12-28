"""Sample the full multiscale position measurement without any D-size arrays.
Only the dense unit tests allocate full grids. One tensor site per axis after the two inverse QFTs."""
import numpy as np
from roots import Grid
import paired_bits as p
import router_gates as gates

def sparse(g,terms,freq=False):
    # Entries are (grid address, weight). None denotes the normalized uniform vector.
    expr=None
    for a,c in terms:
        v=[]
        for j in range(g.d):
            u=0 if a is None else (int(a)>>(j*g.bits))&(g.B-1)
            if freq:
                for k in range(g.bits):
                    x=np.array([1,0]) if a is None else np.exp(2j*np.pi*u*(1<<k)*np.arange(2)/g.B)/np.sqrt(2)
                    v.append(x.reshape(1,2,1).astype(complex))
            else:
                x=np.ones(g.B)/np.sqrt(g.B) if a is None else (np.arange(g.B)==u)
                v.append(x.reshape(1,g.B,1).astype(complex))
        v[0]*=c
        expr=v if expr is None else p.plus(expr,v)
    return p.trim(expr)

def position(g,M):
    # Fuse the corresponding low-to-high bit sites for a single coordinate.
    out=[]
    for j in range(g.d):
        nodes=M[j*g.bits:(j+1)*g.bits]
        z=nodes[0]
        for w in nodes[1:]:z=np.tensordot(z,w,axes=1)
        t=g.bits;h=z.reshape(z.shape[0],*([2]*(2*t)),z.shape[-1])
        order=[0]+list(range(2*t-1,0,-2))+list(range(2*t,0,-2))+[2*t+1]
        h=h.transpose(order).reshape(z.shape[0],g.B,g.B,z.shape[-1])
        x=np.fft.fftn(h,axes=(1,2),norm='ortho')
        out.append(x.reshape(z.shape[0],g.B**2,z.shape[-1]))
    return p.trim(out)
def transform(g,terms,mode='wide',route=True):
    assert g.d>=2
    s=sparse(g,terms);v=sparse(g,terms,True)
    mag=np.linalg.norm(p.right(s)[0])
    s[0]/=mag;v[0]/=mag
    M=p.evolve(v,mode)
    W=position(g,M)
    if not route:return p.right(W)
    e=sparse(g,[(0,1.)]);sgn=1 if p.inner(e,s).real>=0 else -1
    d=p.trim(p.plus(s,e,1,sgn));d[0]/=np.linalg.norm(p.right(d)[0])
    u=[]
    for h,b in zip(W,d):
        z=np.einsum('aijb,cjd->acibd',h.reshape(h.shape[0],g.B,g.B,-1),b.conj())
        u.append(z.reshape(h.shape[0]*b.shape[0],g.B,-1))
    uv=[]
    for a,b in zip(p.trim(u),d):
        t=np.einsum('aib,cjd->acijbd',a,b)
        uv.append(t.reshape(a.shape[0]*b.shape[0],g.B**2,-1))
    return p.right(p.trim(p.plus(W,uv,1.,-2.)))

def sample(g,R,rng):
    f=np.ones(1,complex);a=b=x=0
    for j,t in enumerate(R):
        y=np.tensordot(f,t,axes=1)
        prob=(abs(y)**2).sum(1);u=rng.choice(g.B**2,p=prob/prob.sum())
        f=y[u]/np.sqrt(prob[u]);l,h=divmod(int(u),g.B)
        a|=l<<(j*g.bits);b|=h<<(j*g.bits);x|=((l+h)%g.B)<<(j*g.bits)
    return a,b,x
def check():
    rng=np.random.default_rng(136762)
    errors=[]
    for g in (Grid(3,1),Grid(2,2),Grid(3,2),Grid(2,3)):
        for idx in (0,1,2):
            s=np.zeros(g.M);terms=[(None,.6 if idx==0 else .04)]
            s[:]=terms[0][1]/np.sqrt(g.M)
            for i in range(3):
                j=int(rng.integers(g.M));c=rng.normal()
                terms.append((j,c));s[j]+=c
            s/=np.linalg.norm(s)
            for mode in ('AB','wide','weak'):
                for route in (True,False):
                    T=transform(g,terms,mode,route)
                    z=T[0][0]
                    for h in T[1:]:z=np.tensordot(z,h,axes=1)
                    o=list(range(2*g.d-2,-1,-2))+list(range(2*g.d-1,0,-2))
                    A=z.reshape((g.B,)*(2*g.d)).transpose(o).reshape(g.M,g.M)
                    err=max(abs((A-gates.dense(g,s,mode,route)).ravel()))
                    errors.append(err)
    print('Full tensor comparisons',len(errors),'max amplitude discrepancy',max(errors),flush=True)
    assert max(errors)<1.e-10
    for m in [8,24,48,80]:
        g=Grid(m//2,2)
        # Sqrt of a sparse empirical distribution with two cells of counts 3 and 5, no floor.
        locations=[int(''.join(map(str,rng.integers(0,2,size=m))),2) for _ in range(2)]
        T=transform(g,list(zip(locations,np.sqrt([3.,5.]))))
        norm=np.linalg.norm(T[0])**2
        assert abs(norm-1)<1.e-10
        out=[sample(g,T,rng) for _ in range(10)]
        assert all(a<g.M and b<g.M and x<g.M for a,b,x in out)
        print('m',m,'max final bond',max(A.shape[-1] for A in T),'norm',norm,'first outcome',out[0],flush=True)
if __name__=='__main__':check()
