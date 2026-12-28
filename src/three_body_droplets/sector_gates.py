"""OpenQASM 2 for position-space rotations controlled by a second amplitude.

The real input s is the nonnegative square root of a pilot distribution.
Each (p,q,r,theta) applies exp(theta*(p q^T - q p^T) tensor r r^T).
Rotations are applied in list order, including noncommuting overlaps.
The final word is a + D*b. decode returns a-b modulo B in each coordinate.
"""
import numpy as np
from base import inverse,select_y
from router_gates import prepare,router_vector,gatecounts
from pair_gates import _basis,_reflection,_real,decode
from chip import export


def _unit(g,y):
    z=_real(g,y)
    norm=np.linalg.norm(z)
    if not np.isfinite(norm) or abs(norm-1)>1.e-8:
        raise ValueError('Expected a normalized real input vector')
    return z/norm


def compile(g,s,planes,momentum=False):
    """Return a complete QASM program with both addresses measured and clean work bits."""
    s=_unit(g,s)
    if s.min()<0:raise ValueError('Expected nonnegative pilot amplitudes')
    U=list(range(g.m))
    V=list(range(g.m,2*g.m))
    work=2*g.m
    ops=prepare(U,s)
    # Keep V in the basis of the previous control. The pending load implements
    # the change from that basis back to physical V. Initially it prepares s.
    frame=s
    for p,q,r,theta in planes:
        theta=float(theta)
        if not np.isfinite(theta):raise ValueError('Nonfinite rotation angle')
        if theta==0:continue
        r=_unit(g,r)
        if not (np.array_equal(r,frame) or np.array_equal(-r,frame)):
            ops+=prepare(V,frame)+inverse(prepare(V,r))
            frame=r
        basis,orient=_basis(g,U,p,q,work)
        # In the signed QR basis the 0-1 plane gets Ry(-2*orient*theta).
        # All higher U bits and all V bits must vanish for the rotation.
        turn=select_y(U[1:]+V,0,U[0],-2*orient*theta,work)
        ops+=basis+turn+inverse(basis)
    ops+=prepare(V,frame)
    if momentum:
        from base import qft
        F=lambda reg:sum((qft(reg[j:j+g.bits]) for j in range(0,g.m,g.bits)),[])
        ops+=F(U)+inverse(F(V))
    else:ops+=_reflection(V,router_vector(s),work)
    return export(ops,work)


def dense(g,s,planes):
    """Independent reference. Compute the two-register exponential for small grids."""
    from scipy.linalg import expm
    s=np.asarray(s,float)
    state=np.kron(s,s)
    for p,q,r,theta in planes:
        K=np.kron(np.outer(p,q)-np.outer(q,p),np.outer(r,r))
        state=expm(theta*K)@state
    d=s.copy()
    d[0]+=1
    J=np.eye(g.M)-2*np.outer(d,d)/(d@d)
    return state.reshape(g.M,g.M)@J


def test():
    from roots import Grid
    import device
    rng=np.random.default_rng(9235214)
    errors=np.zeros(4)
    cases=0
    max_order=np.zeros(2)
    for g in [Grid(1,1),Grid(2,1),Grid(1,3),Grid(3,1),Grid(2,2)]:
        D=g.M
        shape=(g.B,)*g.d
        coords=np.array(np.unravel_index(np.arange(D),shape)).T
        words=np.arange(D*D)
        labels=[]
        for plus in (False,True):
            z=(coords[:,None,:]+(1 if plus else -1)*coords[None,:,:])%g.B
            grid=np.ravel_multi_index(np.moveaxis(z,2,0),shape)
            ids=decode(g,words,plus)
            assert np.array_equal(ids,grid.T.ravel())
            labels.append((ids,grid))
        for i in range(3):
            s=abs(rng.normal(size=D))
            if i==1:s[0]=0.
            if i==2:s=np.ones(D)
            s/=np.linalg.norm(s)
            Z=np.linalg.qr(rng.normal(size=(D,D)))[0].T
            e=np.eye(D)
            a,b,c=Z[0],Z[1],Z[2%D]
            p,q=np.linalg.qr(rng.normal(size=(D,2)))[0].T
            r=rng.normal(size=D);r/=np.linalg.norm(r)
            t=rng.normal(size=D);t/=np.linalg.norm(t)
            A=(a,b,r,.602)
            B=(b,c,t,-.871)
            C=(p,q,-r,1.11)
            trials=[[],[(e[0],-e[1],s,.52)],[(p,q,-s,-1.91)],
                    [A],[A,C],[A,B],[B,A],[A,B,C],[(p,q,s,.1),A,B,C,(a,b,s,.6)]]
            for j,planes in enumerate(trials):
                code=compile(g,s,planes)
                prob,state=device.simulate(code)
                assert len(prob)==D*D and max(state)<D*D
                psi=np.zeros(D*D,complex)
                for addr,y in state.items():psi[addr]=y
                T=dense(g,s,planes)
                target=T.T.ravel()
                phase=np.exp(1j*np.angle(np.vdot(target,psi)))
                err=[max(abs(target*phase-psi)),max(abs(prob-abs(target)**2))]
                folded=[]
                for ids,grid in labels:
                    prob_out=np.bincount(ids,weights=prob,minlength=D)
                    goal=np.bincount(grid.ravel(),weights=abs(T.ravel())**2,minlength=D)
                    folded.append(prob_out)
                    err.append(max(abs(prob_out-goal)))
                    assert abs(prob_out.sum()-1)<1.e-11
                assert max(err)<1.e-11,(g,i,j,err)
                errors=np.maximum(errors,err)
                if j==5:prior=np.array(folded)
                if j==6:max_order=np.maximum(max_order,np.abs(folded-prior).sum(1)/2)
                cases+=1
                if g.m==4 and i==0 and j in (0,1,3,4,5,7):
                    inv=gatecounts(code)
                    print('D',D,'planes',len(planes),'scenario',j,inv,'total',sum(inv['counts'].values()))
    print(cases,'serialized programs, all scratch bits returned to zero')
    print('Max errors for amplitude, joint, difference, sum',errors)
    print('Largest order-sensitive TV for difference and sum decoders',max_order)
    assert min(max_order)>1.e-3

if __name__=='__main__':test()
