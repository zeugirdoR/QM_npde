"""OpenQASM 2 for real plane rotations of the opposite-momentum pair amplitudes.

Both registers start in the same real spatial state. The transform sign on V
is reversed, so equal encoded labels correspond to physical modes (k,-k).
Each (p,q,theta) acts as exp(theta*(p q^T - q p^T)) on those labels only.
A measured word z = a + D*b contributes once, regardless of either address.
"""
import numpy as np
from base import inverse, phase0, qft, select_y
from router_gates import gatecounts, prepare, router_vector
from chip import export


def _reflection(w, h, scratch):
    load = prepare(w, h)
    return inverse(load) + phase0(w, np.pi, scratch) + load


def _real(g, w):
    a = np.asarray(w)
    if a.size != g.M or not np.isrealobj(a) or not np.isfinite(a).all():
        raise ValueError('Expected one finite real coefficient per address')
    return a.astype(float).ravel()


def _basis(g, U, p, q, work):
    """Return a signed QR map B p = sign_p e0, B q = sign_q e1.

    Householder signs avoid loss of precision near coordinate vectors.
    """
    p, q = _real(g,p), _real(g,q)
    if max(abs(p@p-1),abs(q@q-1),abs(p@q)) > 1.e-8:
        raise ValueError('Each pair of plane vectors must be orthonormal')
    p /= np.linalg.norm(p)
    q -= (p@q)*p
    q /= np.linalg.norm(q)
    a = -1 if p[0]>=0 else 1
    h = p.copy()
    h[0] -= a
    h /= np.linalg.norm(h)
    q -= 2*(h@q)*h
    q[0] = 0.
    b = -1 if q[1]>=0 else 1
    q[1] -= b
    q /= np.linalg.norm(q)
    return _reflection(U,h,work)+_reflection(U,q,work), a*b


def pair_ops(g, U, V, planes, work):
    """Change the V label to U XOR V. The V=0 sector contains all equal pairs.

    A basis map and its inverse cancel on every unequal pair. Only the Ry
    between them is conditional. The final XOR restores the original labels.
    """
    ops = []
    for p,q,angle in planes:
        theta = float(angle)
        if not np.isfinite(theta):
            raise ValueError('Nonfinite plane angle')
        if theta == 0:
            continue
        basis, orientation = _basis(g,U,p,q,work)
        rot = select_y(U[1:]+V, 0, U[0], -2*orientation*theta, work)
        ops += basis+rot+inverse(basis)
    if not ops:
        return []
    xor = [('cx',u,v) for u,v in zip(U,V)]
    return xor + ops + inverse(xor)


def compile(g, s, planes):
    """Prepare, scatter, transform back, route V and measure both registers."""
    s = _real(g,s)
    norm = np.linalg.norm(s)
    if not np.isfinite(norm) or not norm>0:
        raise ValueError('Expected nonzero finite root norm')
    s /= norm
    U = list(range(g.m))
    V = list(range(g.m,2*g.m))
    work = 2*g.m
    ops = prepare(U,s)+prepare(V,s)
    scatter = pair_ops(g,U,V,planes,work)
    if scatter:
        def F(w):
            return sum((qft(w[j:j+g.bits]) for j in range(0,g.m,g.bits)),[])
        transforms = F(U)+inverse(F(V))
        ops += transforms+scatter+inverse(transforms)
    ops += _reflection(V,router_vector(s),work)
    return export(ops,work)


def decode(g,z,plus=False):
    """Return a-b (or a+b with plus=True) coordinatewise modulo B."""
    z = np.asarray(z)
    if z.dtype.kind not in 'iu' or np.any(z<0) or np.any(z>=g.M**2):
        raise ValueError('Expected a valid integer raw word for each shot')
    if z.ndim==0:
        a,b = int(z)%g.M,int(z)//g.M
        y = 0
    else:
        z = z.astype(np.int64 if g.m<32 else np.uint64,copy=False)
        a,b = z%g.M,z//g.M
        y = np.zeros_like(z)
    for j in range(g.d):
        shift = j*g.bits
        x1,x2 = a>>shift,b>>shift
        y |= (((x1+x2) if plus else (x1-x2)) & (g.B-1)) << shift
    return y


def dense(g,s,planes):
    """Small independent reference in the full pair space, without QR."""
    from scipy.linalg import expm
    s = np.asarray(s,dtype=float).ravel()
    s = s/np.linalg.norm(s)
    coords = np.array(np.unravel_index(np.arange(g.M),(g.B,)*g.d)).T
    F = np.exp((2j*np.pi/g.B)*(coords@coords.T))/np.sqrt(g.M)
    v = F@s
    M = np.outer(v,v.conj())
    a = np.diag(M).copy()
    for p,q,theta in planes:
        a = expm(theta*(np.outer(p,q)-np.outer(q,p)))@a
    np.fill_diagonal(M,a)
    d = s.copy()
    d[0] += 1 if s[0]>=0 else -1
    J = np.eye(g.M)-2*np.outer(d,d)/(d@d)
    return F.conj().T@M@F@J


def test():
    import device
    from roots import Grid
    rng = np.random.default_rng(7580412)
    maxima = np.zeros(4)
    n = 0
    for g in [Grid(2,1),Grid(1,3),Grid(3,1),Grid(2,2)]:
        D = g.M
        shape = (g.B,)*g.d
        coords = np.array(np.unravel_index(np.arange(D),shape)).T
        words = np.arange(D*D)
        ids = []
        for plus in (False,True):
            xy = (coords[:,None,:]+(1 if plus else -1)*coords[None,:,:])%g.B
            grid = np.ravel_multi_index(np.moveaxis(xy,2,0),shape)
            decoded = decode(g,words,plus)
            assert np.array_equal(decoded,grid.T.ravel())
            assert all(decode(g,int(i),plus)==decoded[i] for i in words)
            ids.append((decoded,grid))
        for case in range(3):
            s = rng.normal(size=D)
            if case==0:
                s = abs(s)
            elif case==1:
                s[0] = -abs(s[0])
            else:
                s[:2] = 0
            s /= np.linalg.norm(s)
            # Both physical cross-band cases and general QR edge cases.
            Z = np.linalg.qr(rng.normal(size=(D,D)))[0].T
            Y = np.pad(np.linalg.qr(rng.normal(size=(D-1,D-1)))[0].T,((0,0),(1,0)))
            e = np.eye(D)
            scenarios = [
                [],
                [(e[1],e[2],np.pi/2)],
                [(e[0],-e[1],-.9)],
                [(Y[0],Y[1],.31)],
                [(Y[0],Y[1],-.78),(Y[1],Y[2],.4)],
                [(Z[0],Z[1],.782),(Z[2],Z[3],-2.)],
                [(Z[0],Z[1],-.13),(Z[1],Z[2],1.28),(Z[0],Z[1],-.13)]]
            for j,planes in enumerate(scenarios):
                code = compile(g,s,planes)
                p,state = device.simulate(code)
                assert max(state)<D*D and len(p)==D*D
                psi = np.zeros(D*D,complex)
                for k,a in state.items():
                    psi[k]=a
                T = dense(g,s,planes)
                ideal = T.T.ravel()
                assert abs(np.linalg.norm(ideal)-1)<1.e-12
                phase = np.exp(1j*np.angle(np.vdot(ideal,psi)))
                err = [np.max(abs(psi-phase*ideal)),np.max(abs(p-abs(ideal)**2))]
                for labels,grid in ids:
                    q = np.bincount(labels,weights=p,minlength=D)
                    target = np.bincount(grid.ravel(),weights=abs(T.ravel())**2,minlength=D)
                    if not planes:
                        assert np.max(abs(q-s*s))<1.e-12
                    err.append(np.max(abs(q-target)))
                assert max(err)<1.e-11,(g,case,j,err)
                maxima = np.maximum(maxima,err)
                n+=1
                if g.m==4 and case==0 and j in (0,3,4,6):
                    inv = gatecounts(code)
                    print('D',D,'planes',len(planes),inv,'total',sum(inv['counts'].values()))
    print(n,'serialized gate replays, scratch clean in all cases')
    print('maximum error for amplitudes, joint, difference and sum probabilities',maxima)


if __name__=='__main__':
    test()
