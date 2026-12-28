"""Tensor sampling of the reflected protected echo with a shell phase on both axes.

The only full-grid calculations below are the small independent reference tests.
The simulation uses paired bit sites for the echo, then one site per grid axis.
A dyadic box is a product of one-dimensional indicators. The difference of
nested boxes gives each frequency shell. There is no fixed bond cutoff.
"""
import time
import numpy as np
import paired_bits as p
import pair_readout as read
import echo_tensor as echo
import overlap as o
from roots import Grid


def fuse_digits(g, x):
    """Convert a one-register bit MPS to a grid-coordinate MPS, low bits first."""
    out=[]
    for j in range(g.d):
        group=x[j*g.bits:(j+1)*g.bits]
        z=group[0]
        for node in group[1:]:
            z=np.tensordot(z,node,axes=1)
        axes=[0]+list(range(g.bits,0,-1))+[g.bits+1]
        out.append(z.transpose(axes).reshape(z.shape[0],g.B,-1))
    return p.trim(out)


def tensor_product(a,b):
    return [np.einsum('aib,cjd->acijbd',x,y).reshape(
        x.shape[0]*y.shape[0],x.shape[1]*y.shape[1],-1) for x,y in zip(a,b)]


def phased_correction(g, M, theta):
    """Return the digit MPS of (exp(i theta_shell)-1) M[:,0] or None."""
    theta=np.asarray(theta,float)
    if theta.shape!=(g.bits+1,) or not np.isfinite(theta).all() or theta[0]!=0:
        raise ValueError('theta needs a zero DC angle and one finite angle per shell')
    if not np.any(theta):return None
    # Collapse just the second frequency to DC for the row/column update.
    # The unmodified full state remains in the simulator; no outcome is selected.
    col=p.trim([x[:,[0,2],:] for x in M])
    z=fuse_digits(g,col)
    idx=np.arange(g.B);rad=np.minimum(idx,g.B-idx)
    # B_0 = DC, B_j = product of |k_axis| <= 2^(j-1), j>=1.
    # Summation by parts represents sum_j c_j(B_j-B_{j-1}) in bits+1 terms.
    c=np.expm1(1j*theta)
    weights=c-np.r_[c[1:],0j]
    result=None
    for j,weight in enumerate(weights):
        if weight==0:continue
        radius=0 if not j else 1<<(j-1)
        box=[a*(rad<=radius)[None,:,None] for a in z]
        box[0]*=weight
        result=box if result is None else p.trim(p.plus(result,box))
    return result


def transform(g,terms,theta,mode='wide',reflect=True):
    """Right-canonical joint state for a real root given by (cell, weight) pairs.
    Use cell=None for a normalized uniform reference. Terms are normalized here.
    For the defended schedule the pair matrix is symmetric even when complex.
    """
    if g.d<2 or g.m<3:raise ValueError('Need at least two axes and three bits')
    terms=list(terms)
    s=read.sparse(g,terms);v=read.sparse(g,terms,True)
    norm=np.linalg.norm(p.right(s)[0])
    if norm==0:raise ValueError('Zero input')
    s[0]/=norm;v[0]/=norm
    M=echo.spectral(v,mode,reflect)
    u=phased_correction(g,M,theta)
    W=read.position(g,M)
    del M
    if u is not None:
        # F†(M+u e0^T+e0 u^T)(F†)^T. The transform of e0 is uniform.
        h=[np.fft.fft(a,axis=1,norm='ortho') for a in u]
        bg=read.sparse(g,[(None,1.)])
        W=p.trim(p.plus(W,tensor_product(h,bg)))
        W=p.trim(p.plus(W,tensor_product(bg,h)))
    # Apply the Householder J_s on the second spatial register.
    e=read.sparse(g,[(0,1.)])
    s0=sum(c/(np.sqrt(float(g.M)) if a is None else 1) for a,c in terms if a in (None,0))
    d=p.trim(p.plus(s,e,1,1 if s0>=0 else -1))
    d[0]/=np.linalg.norm(p.right(d)[0])
    col=[]
    for a,b in zip(W,d):
        x=np.einsum('aijb,cjd->acibd',a.reshape(a.shape[0],g.B,g.B,-1),b.conj())
        col.append(x.reshape(a.shape[0]*b.shape[0],g.B,-1))
    return p.right(p.trim(p.plus(W,tensor_product(p.trim(col),d),1.,-2.)))


def dense_reference(g,s,theta,mode,reflect):
    """Literal forward scatter and selective inverse, explicit phase and J."""
    shape=(g.B,)*g.d
    v=np.fft.ifftn(s.reshape(shape),norm='ortho').ravel()
    seq=o.sequence(mode,g.m)
    M=o.direct(v,seq,False)
    z=np.arange(g.M)==0
    gates=[]
    for key,t in seq:
        perm=o.perm(g.M,key);z=z|z[perm]
        gates.append((z,perm,t))
    for mask,perm,t in reversed(gates):
        a,b=o.ab(-t);keep=np.diag(M).copy()
        M=np.where(mask[:,None]|mask[None,:],a*M+b*M[np.ix_(perm,perm)],M)
        np.fill_diagonal(M,keep)
    if reflect:M=o.reflect(M,v)
    coord=np.indices(shape).reshape(g.d,-1)
    r=np.minimum(coord,g.B-coord).max(axis=0)
    shells=np.zeros(g.M,int)
    shells[1:]=1+np.ceil(np.log2(r[1:])).astype(int)
    phase=np.exp(1j*np.asarray(theta)[shells])
    M[:,0]*=phase;M[0,:]*=phase
    W=np.fft.fftn(M.reshape(shape*2),norm='ortho').reshape(g.M,g.M)
    d=s.copy();d[0]+=1 if s[0]>=0 else -1;d/=np.linalg.norm(d)
    return W-2*np.outer(W@d,d)


def dense_small(g,state):
    z=state[0][0]
    for h in state[1:]:z=np.tensordot(z,h,axes=1)
    axes=list(range(2*g.d-2,-1,-2))+list(range(2*g.d-1,0,-2))
    return z.reshape((g.B,)*(2*g.d)).transpose(axes).reshape(g.M,g.M)


def check_small():
    rng=np.random.default_rng(57027);errors=[];changes=[]
    for g in (Grid(3,1),Grid(2,2),Grid(3,2),Grid(2,3)):
        for i in range(3):
            terms=[(None,.3)] if i!=2 else []
            for a in rng.choice(g.M,3,replace=False):
                terms.append((int(a),rng.normal() if i==0 else rng.random()))
            s=np.zeros(g.M)
            for a,c in terms:
                if a is None:s+=c/np.sqrt(g.M)
                else:s[a]+=c
            s/=np.linalg.norm(s)
            angles=np.r_[0.,rng.uniform(-np.pi,np.pi,size=g.bits)]
            for mode in ('AB','BA','weak','wide'):
                for reflect in (False,True):
                    state=transform(g,terms,angles,mode,reflect)
                    T=dense_small(g,state)
                    X=dense_reference(g,s,angles,mode,reflect)
                    err=np.max(abs(T-X));errors.append(err)
                    assert err<1.e-10,(g,mode,reflect,err)
                    assert abs(np.linalg.norm(state[0])**2-1)<1.e-10
                    W=dense_reference(g,s,np.zeros_like(angles),mode,reflect)
                    changes.append(np.linalg.norm(W-X))
    print('Scaled pair/dense amplitude checks',len(errors),'max error',max(errors),
          'largest phase-induced state change',max(changes),flush=True)
    assert max(changes)>.1


def stress(m=80,background=False):
    """Two occupied cells. With background=True add a finite uniform amplitude."""
    start=time.perf_counter();rng=np.random.default_rng(532961)
    g=Grid(m//2,2)
    keys=[int(''.join(map(str,rng.integers(0,2,size=m))),2) for _ in range(2)]
    terms=list(zip(keys,np.sqrt([3.,5.])))
    if background:terms.append((None,1.))
    state=transform(g,terms,[0,.4,1.1])
    norm=np.linalg.norm(state[0])**2
    assert abs(norm-1)<1.e-10
    out=[read.sample(g,state,rng) for _ in range(10)]
    assert all(0<=a<g.M and 0<=b<g.M and 0<=x<g.M for a,b,x in out)
    print('m',m,'background',background,'max final bond',max(A.shape[-1] for A in state),
          'norm squared',norm,'first joint and decoded outcome',out[0],
          'seconds',round(time.perf_counter()-start,3),flush=True)


if __name__=='__main__':
    import sys
    check_small()
    if '--full' in sys.argv:stress(24,True)
    if '--small' not in sys.argv:stress(80)
