"""OpenQASM 2 for a phase applied only to spectral pairs (k,0) and (0,k).

One phase table is shared between the two axes. The computation erases all
workspace before reading both registers. decode and gatecounts are re-exported.
"""
import numpy as np
from base import inverse, phase0, qft
from router_gates import decode, gatecounts
import chip
import router_gates as rg
import echo_gates as eg


def axis_phase(U, V, theta, work):
    """Phase lookup at (U XOR V) if exactly one register is zero, else 0."""
    if not np.any(theta):
        return []
    flag=work
    addr=list(range(work+1,work+1+len(U)))
    compute=[]
    for wire in (U,V):
        flip=[('x',q) for q in wire]
        # mcx returns its conjunction scratch to zero. Reuse it for addr.
        compute+=flip+rg.mcx(wire,flag,work+1)+inverse(flip)
    compute+=[('cx',v,u) for u,v in zip(U,V)]
    compute+=[('ccx',flag,u,j) for u,j in zip(U,addr)]
    # Off the axes the lookup returns theta[0]=0. The synthesized diagonal
    # has one common global phase on all inputs, without path-dependent phases.
    return compute+chip.diagonal(addr,theta)+inverse(compute)


def compile(g,s,theta,mode='AB',reflect=True,literal=False):
    """Return a program measuring all 2m data bits in the position basis.

    theta is real, indexed in the same flattening as Grid.labels and zero at
    DC. Symmetry theta[k]=theta[-k] is a property of the statistical design.
    """
    s=np.asarray(s)
    theta=np.asarray(theta)
    for arr in (s,theta):
        if arr.size!=g.M or not np.isrealobj(arr) or not np.all(np.isfinite(arr)):
            raise ValueError('s and theta must each contain one finite real value per grid cell')
    theta=theta.astype(float).ravel()
    if theta[0]!=0:
        raise ValueError('DC must have zero phase')
    s=s.astype(float).ravel()
    norm=np.linalg.norm(s)
    if not np.isfinite(norm) or norm<=0:
        raise ValueError('Invalid pilot norm')
    s=s/norm
    if not np.any(theta):
        return eg.compile(g,s,mode=mode,reflect=reflect,literal=literal)
    U=list(range(g.m));V=list(range(g.m,2*g.m))
    work=2*g.m
    plan=list(eg._schedule(g.m,mode,1.))
    loaders=[rg.prepare(w,s) for w in (U,V)]
    transforms=[sum((qft(w[j*g.bits:(j+1)*g.bits]) for j in range(g.d)),[]) for w in (U,V)]
    ops=loaders[0]+transforms[0]+loaders[1]+transforms[1]
    if plan:
        ops+=eg.scatter(U,V,plan,work,literal)
        if reflect:
            for w,L,F in zip((U,V),loaders,transforms):
                # Reflection R_v in frequency space, v=F s. Unlike the
                # phase-free circuit, no transform can cancel through the mask.
                ops+=inverse(F)+inverse(L)+phase0(w,np.pi,work)+L+F
    # In base mode the input is v tensor v. Its two reflections act as +1.
    ops+=axis_phase(U,V,theta,work)
    ops+=inverse(transforms[0])+inverse(transforms[1])
    L=rg.prepare(V,rg.router_vector(s))
    ops+=inverse(L)+phase0(V,np.pi,work)+L
    return chip.export(ops,work)


def dense(g,s,theta,mode='AB',reflect=True,literal=False):
    """Small independent reference applying the diagonal by array indexing."""
    import protected
    from overlap import reflect as reflect_matrix
    s=np.asarray(s,float).ravel()
    s=s/np.linalg.norm(s)
    phase=np.exp(1j*np.asarray(theta,float).ravel())
    shape=(g.B,)*g.d
    v=np.fft.ifftn(s.reshape(shape),norm='ortho').ravel()
    M=protected.echo(np.outer(v,v),mode,literal=literal)
    if reflect:
        M=reflect_matrix(M,v)
    M[1:,0]*=phase[1:]
    M[0,1:]*=phase[1:]
    W=np.fft.fftn(M.reshape(shape*2),norm='ortho').reshape(g.M,g.M)
    d=s.copy()
    d[0]+=1 if s[0]>=0 else -1
    return W-2*np.outer(W@d,d)/np.dot(d,d)


def check():
    import device
    from roots import Grid
    from itertools import product
    rng=np.random.default_rng(59875)
    maxerr=np.zeros(4);trials=0
    for g in [Grid(3,1),Grid(2,2)]:
        D=g.M;shape=(g.B,)*g.d
        coords=np.array(np.unravel_index(np.arange(D),shape)).T
        neg=np.ravel_multi_index((-coords%g.B).T,shape)
        sums=(coords[:,None,:]+coords[None,:,:])%g.B
        folded=np.ravel_multi_index(np.moveaxis(sums,-1,0),shape)
        ids=decode(g,np.arange(D*D))
        assert np.array_equal(ids,folded.T.ravel())
        for j in range(3):
            s=rng.normal(size=D)
            if j==0:
                s=abs(s)
                angles=rng.uniform(0,np.pi/2,D)
                theta=(angles+angles[neg])/2
            elif j==1:
                s[0]=-abs(s[0])
                theta=np.where(np.max(np.minimum(coords,g.B-coords),axis=1)==1,np.pi/2,.47)
            else:
                s=abs(s);s[:2]=0.
                theta=np.zeros(D)
            theta[0]=0.
            assert np.array_equal(theta,theta[neg])
            s/=np.linalg.norm(s)
            for mode,ref in product(['AB','BA','weak','wide','base'],[True,False]):
                A=dense(g,s,theta,mode,ref,False)
                B=dense(g,s,theta,mode,ref,True)
                exact=A.T.ravel()
                target=np.bincount(folded.ravel(),weights=abs(A.ravel())**2,minlength=D)
                assert abs(target.sum()-1)<1e-11
                for literal in [False,True]:
                    text=compile(g,s,theta,mode,ref,literal)
                    p,state=device.simulate(text)
                    assert len(p)==D**2 and max(state)<D**2
                    psi=np.zeros(D**2,complex)
                    for i,z in state.items():psi[i]=z
                    q=np.bincount(ids,weights=p,minlength=D)
                    relative=np.exp(1j*np.angle(np.vdot(exact,psi)))
                    err=[abs(A-B).max(),abs(p-abs(exact)**2).max(),
                         abs(q-target).max(),abs(psi-relative*exact).max()]
                    assert max(err)<2.e-11,(g,j,mode,ref,literal,err)
                    maxerr=np.maximum(maxerr,err);trials+=1
                    if mode in ('AB','wide','base') and j==0 and not literal and g.M==16:
                        inv=gatecounts(text)
                        print(mode,'reflect',ref,inv,'total',sum(inv['counts'].values()))
    print('replays',trials,'max error in literal/compiled, joint, folded and full amplitude',maxerr)
    print('All work bits clean. Each measured pair contributes exactly once.')


if __name__=='__main__':
    check()
