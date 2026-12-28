"""Classical tensor simulation of protected echo scattering and the routed readout.

Only the small-grid reference checks allocate a full register. With joint address
bit pairs as sites, masks are sums of a constant number of product indicators
for the schedules used here. No fixed bond cutoff is imposed. As in paired_bits,
the SVD discards singular values below 2e-13 for numerical roundoff.
"""
import time
import numpy as np
import paired_bits as p
import pair_readout as read
import overlap as o
from roots import Grid


def cube(m, free, value=0):
    """Indicator of a binary subcube. Integer mask free marks unconstrained bits."""
    out=[]
    for i in range(m):
        row=[1.,1.] if (free>>i)&1 else ([0.,1.] if (value>>i)&1 else [1.,0.])
        out.append(np.array(row,dtype=complex).reshape(1,2,1))
    return out


def outside(m, mode, stage):
    """Complement of Z_j for j=stage (one-based), Z_j = Z_{j-1} union P_j Z_{j-1}."""
    D=1<<m
    full=cube(m,D-1)
    if mode=='wide':
        if stage<m:
            free=(1<<stage)-1 if stage==m-1 else (1<<(stage+1))-2
            return p.plus(full,cube(m,free),1,-1)
        # After A the lower half is reached. B adds its two neighboring labels.
        hi=D//2
        return p.plus(cube(m,hi-1,hi),p.plus(cube(m,0,hi),cube(m,0,D-1)),1,-1)
    if mode not in ('AB','BA','weak'):
        raise ValueError('Expected AB, BA, weak, or wide')
    reached={0}
    for key,_ in o.sequence(mode,m)[:stage]:
        sigma=1 if key=='A' else -1
        reached|={(x+sigma*(1-2*(x&1)))%D for x in reached}
    for x in sorted(reached):full=p.plus(full,cube(m,0,x),1,-1)
    return full


def restrict(delta,mask):
    """Multiply a two-register state by the product of the two outside flags."""
    # Filtering one arm at a time avoids multiplying both bond factors at once.
    for idx in ([0,0,1,1],[0,1,0,1]):
        z=[]
        for a,b in zip(delta,mask):
            v=np.einsum('aib,cid->acibd',a,b[:,idx,:])
            z.append(v.reshape(a.shape[0]*b.shape[0],4,-1))
        delta=p.trim(z)
    return delta


def spectral(v,mode='wide',reflect=True):
    m=len(v)
    if m<3:raise ValueError('Use at least three address bits per register.')
    initial=p.product(v,v)
    raw=initial.copy()
    protected=initial.copy()
    for j,(key,theta) in enumerate(o.sequence(mode,m),1):
        a,b=o.ab(theta)
        if key=='B':
            moved=p.adjacent(raw)
            delta=p.trim(p.plus(raw,moved,-b,b))
            raw=p.trim(p.plus(raw,moved,a,b))
        else:
            k=key if isinstance(key,int) else 0
            local=raw[k]
            delta=raw.copy()
            delta[k]=b*(local[:,::-1,:]-local)
            raw[k]=a*local+b*local[:,::-1,:]
        # Before j, raw and protected agree if both labels are outside Z_j.
        # Therefore this sum of masked increments is exactly the protected state.
        protected=p.trim(p.plus(protected,restrict(delta,outside(m,mode,j))))
    # The simultaneous permutations and the masks preserve equality. Restore
    # the untouched diagonal once, instead of tracking it in every increment.
    M=p.trim(p.plus(protected,p.ondiag(p.plus(initial,protected,1,-1))))
    if not reflect:return M
    u=p.contract_right(M,v)
    z=p.trim(p.plus(u,v,-2,2*p.inner(v,u)))
    return p.trim(p.plus(p.plus(M,p.product(z,v)),p.product(v,z)))


def transform(g,terms,mode='wide',reflect=True):
    """Return a right-canonical joint MPS after inverse transforms and J_s.

    Each term is (position label, real coefficient), or (None, coefficient)
    for a normalized uniform background. The input is normalized internally.
    Each final tensor has both position digits of one grid coordinate as a site.
    """
    assert g.d>=2 and g.m>=3
    terms=list(terms)
    s=read.sparse(g,terms);v=read.sparse(g,terms,True)
    mag=np.linalg.norm(p.right(s)[0])
    if mag==0:raise ValueError('Nonzero input required')
    s[0]/=mag;v[0]/=mag
    W=read.position(g,spectral(v,mode,reflect))
    e=read.sparse(g,[(0,1.)])
    # Compute the sign from the supplied coefficients so a sparse exact zero
    # is not mistaken for a tiny negative value after tensor factorization.
    s0=sum(c/(np.sqrt(float(g.M)) if a is None else 1) for a,c in terms if a in (None,0))
    d=p.trim(p.plus(s,e,1,1 if s0>=0 else -1))
    d[0]/=np.linalg.norm(p.right(d)[0])
    u=[]
    for h,b in zip(W,d):
        z=np.einsum('aijb,cjd->acibd',h.reshape(h.shape[0],g.B,g.B,-1),b.conj())
        u.append(z.reshape(h.shape[0]*b.shape[0],g.B,-1))
    uv=[]
    for a,b in zip(p.trim(u),d):
        z=np.einsum('aib,cjd->acijbd',a,b)
        uv.append(z.reshape(a.shape[0]*b.shape[0],g.B**2,-1))
    return p.right(p.trim(p.plus(W,uv,1.,-2.)))


def dense_reference(g,s,mode,reflect):
    """Independent forward scatter followed by the selective inverse pulses."""
    shape=(g.B,)*g.d
    v=np.fft.ifftn(s.reshape(shape),norm='ortho').ravel()
    seq=o.sequence(mode,g.m)
    M=o.direct(v,seq,False)
    z=np.zeros(g.M,bool);z[0]=True;gates=[]
    for key,t in seq:
        perm=o.perm(g.M,key);z=z|z[perm]
        gates.append((z,perm,t))
    for mask,perm,t in reversed(gates):
        a,b=o.ab(-t);keep=np.diag(M).copy()
        M=np.where(mask[:,None]|mask[None,:],a*M+b*M[np.ix_(perm,perm)],M)
        np.fill_diagonal(M,keep)
    if reflect:M=o.reflect(M,v)
    W=np.fft.fftn(M.reshape(shape*2),norm='ortho').reshape(g.M,g.M)
    d=s.copy();d[0]+=1 if s[0]>=0 else -1;d/=np.linalg.norm(d)
    return W-2*np.outer(W@d,d)


def check():
    rng=np.random.default_rng(65619);errors=[]
    for g in (Grid(3,1),Grid(2,2),Grid(3,2),Grid(2,3)):
        for test in range(3):
            terms=[]
            if test!=2:terms.append((None,.3))
            for a in rng.choice(g.M,3,replace=False):
                terms.append((int(a),rng.normal() if test==0 else rng.random()))
            s=np.zeros(g.M)
            for a,c in terms:
                if a is None:s+=c/np.sqrt(g.M)
                else:s[a]+=c
            s/=np.linalg.norm(s)
            for mode in ('AB','BA','weak','wide'):
                for reflect in (False,True):
                    state=transform(g,terms,mode,reflect)
                    z=state[0][0]
                    for h in state[1:]:z=np.tensordot(z,h,axes=1)
                    axes=list(range(2*g.d-2,-1,-2))+list(range(2*g.d-1,0,-2))
                    T=z.reshape((g.B,)*(2*g.d)).transpose(axes).reshape(g.M,g.M)
                    err=np.max(abs(T-dense_reference(g,s,mode,reflect)))
                    errors.append(err)
                    assert err<1.e-10,(g,mode,reflect,err)
    print('Full tensor vs selective echo comparisons',len(errors),'max amplitude error',max(errors),flush=True)
    for m in (8,24,48,80):
        g=Grid(m//2,2)
        keys=[int(''.join(map(str,rng.integers(0,2,size=m))),2) for _ in range(2)]
        terms=list(zip(keys,np.sqrt([3.,5.])))
        for reflect in (False,True):
            start=time.perf_counter()
            state=transform(g,terms,'wide',reflect)
            norm=np.linalg.norm(state[0])**2
            assert abs(norm-1)<1.e-10
            out=[read.sample(g,state,rng) for _ in range(10)]
            assert all(0<=a<g.M and 0<=b<g.M and 0<=x<g.M for a,b,x in out)
            print('m',m,'reflect',reflect,'max final bond',max(A.shape[-1] for A in state),
                  'norm',norm,'first joint and decoded outcome',out[0],
                  'seconds',round(time.perf_counter()-start,3),flush=True)


if __name__=='__main__':check()
