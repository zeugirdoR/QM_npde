"""Transformed Haar columns, sign-sensitive counterexample and compression bounds.

Run OPENBLAS_NUM_THREADS=1 python3 -B op_structure.py > op_structure.txt from
this folder after building the bundled libhm.so. No timings or gate compiler.
"""
import numpy as np
import dynamic as dy
import memory as mem
import hm_graph
import hm_fast

THETA = .35
ANGLES = (.35, 1.2, -.075, 1.7)


def sweep(x, inv=False):
    """Apply L or L^T to kets held in rows. Rotate all pairs except lower p=0."""
    z = np.array(x, copy=True, dtype=float, order='C')
    N = z.shape[-1]
    n = N.bit_length()-1
    c = np.sqrt(.5)
    s = -c if inv else c
    for i in (reversed(range(n)) if inv else range(n)):
        step = 1 << i
        block = z.reshape(-1, N//(2*step), 2, step)
        lo, hi = block[:,:,0],block[:,:,1]
        oldlo,oldhi = lo[:,0,0].copy(),hi[:,0,0].copy()
        lo[:],hi[:] = c*lo-s*hi,s*lo+c*hi
        lo[:,0,0],hi[:,0,0] = oldlo,oldhi
    return z


def unitary(x, theta):
    z = np.array(x, copy=True)
    lo,hi = z[...,::2],z[...,1::2]
    hi[:] = sweep(hi, True)
    a,b = lo[...,1:],hi[...,1:]
    c,s = np.cos(theta),np.sin(theta)
    a[:],b[:] = c*a-s*b,s*a+c*b
    hi[:] = sweep(hi)
    return z


def count_prediction(x, m):
    """Uniform pilot, sin(theta) nonzero, abs(tan(theta)) < 1/sqrt(2)."""
    a = x >> 1
    D = 1 << m
    return np.where(a == 0, D//2+m-1, D-1-(a & -a))


def check_sweep():
    err = 0.
    for n in range(1,9):
        N = 1 << n
        actual = sweep(np.eye(N)).T
        expected = np.zeros_like(actual)
        expected[0,0] = 1.
        for p in range(1,N):
            low = (p&-p).bit_length()-1
            for q in range(1,N):
                high = q.bit_length()-1
                if low <= high:
                    scale = np.sqrt((1.+int(low==high))/N)
                    expected[p,q] = (-1.)**((q & ~p).bit_count())*scale
        err = max(err, np.max(np.abs(actual-expected)))
        assert err < 1.e-13
    print('Largest L entry error vs single-path formula, n=1..8: %.4g' % err)


def columns(m, all_cells=True):
    D = 1 << m
    r = np.full(D,1/np.sqrt(D))
    frame = dy.Frame(r)
    examples = sorted({0,1,2,3,D//2,2*(D//6),D-1})
    which = np.arange(D) if all_cells else np.array(examples)
    counts, leaks, reps = [],[],[]
    peak = 0.
    smallest = np.inf
    for start in range(0,len(which),64):
        x = which[start:start+64]
        e = np.zeros((len(x),D))
        e[np.arange(len(x)),x] = 1.
        path = frame.apply(e)
        transformed = unitary(path,-THETA)
        detail = transformed[:,1:]
        mask = np.abs(detail)>1.e-12
        total = mask.sum(1)
        np.testing.assert_array_equal(total,count_prediction(x,m))
        assert np.all(np.count_nonzero(path[:,1:],axis=1)==m)
        peak = max(peak,np.max(abs(transformed[:,0]-r[x])),
                   np.max(abs((transformed**2).sum(1)-1)))
        assert peak<1.e-12
        smallest = min(smallest, np.min(np.abs(detail[mask])))
        leak = np.sum((path==0.)*(transformed**2),axis=1)
        counts.extend(total)
        leaks.extend(leak)
        for j,i in enumerate(x):
            if i not in examples:
                continue
            profile = np.sort(transformed[j]**2)[::-1]
            r99 = np.searchsorted(np.cumsum(profile),.99)+1
            r999 = np.searchsorted(np.cumsum(profile),.999)+1
            reps.append((i,total[j],leak[j],r99,r999))
    print('%2d %7d %7d %9d %9.2f %9d %.9f %.9f %.9f %.3g %.3g' %
          (m,D,len(which),min(counts),np.mean(counts),max(counts),
           min(leaks),np.mean(leaks),max(leaks),smallest,peak))
    for row in reps:
        print('  x=%7d  details=%7d  outside=%.9f  n99=%7d  n999=%7d' % row)


def bounds(frame,u,w,Z,theta,xi,gamma,eta):
    """Compare exact laws, the unmixed law and the positive residual surrogate."""
    R = w[:,None]*Z
    R[0] = u
    theta_rows = unitary(R.T,theta)
    Y = frame.apply(theta_rows,inv=True)
    Y0 = frame.apply(R.T,inv=True)
    q,q0 = (Y**2).sum(0),(Y0**2).sum(0)
    mass = w[2:]@w[2:]
    overlap = 1-(1-np.cos(theta))*mass
    np.testing.assert_allclose((Y*Y0).sum(),overlap,rtol=0.,atol=1.e-12)
    sigma = np.linalg.norm(u)
    sign = hm_fast.signed_overlap(xi,u,gamma,eta)
    np.testing.assert_allclose(sign,Z@u,rtol=0.,atol=1.e-12)
    d = frame.apply(unitary(w*sign/sigma,theta),inv=True)
    rho = w@w-d@d
    base = (sigma*frame.r+d)**2
    surrogate = base + rho*frame.r**2
    assert rho > -1.e-13 and np.min(q-base)>-1.e-13
    np.testing.assert_allclose([q.sum(),q0.sum(),surrogate.sum()],1.,atol=1.e-12,rtol=0.)
    h2 = lambda x,y: .5*np.sum((np.sqrt(x)-np.sqrt(y))**2)
    assert h2(q,q0) <= 1-overlap+1.e-12
    assert .5*np.abs(q-surrogate).sum() <= rho+1.e-12
    return q,q0,rho


def counterexample():
    r = np.ones(4)*.5
    F = dy.Frame(r)
    h,v = np.sqrt(.75),.5
    Z = mem.compiled(2,*ANGLES).Z
    xi = mem.emitted(2,*ANGLES[:2])
    phi = hm_graph.phase(2)
    print('m=2, x=0, previous emitter and return, theta=.35, Z[3,0]=%.12g' % Z[3,0])
    for sign in (-1,1):
        w = np.array([0.,0.,0.,sign*v])
        s = F.apply(w,inv=True)
        b = h*r+s
        assert min(b)>0 and abs(b@b-1)<1.e-13
        data = mem.Data(F,h*r,s)
        u = phi*data.a
        q,q0,rho = bounds(F,u,w,Z,THETA,xi,*ANGLES[2:])
        _,old = mem.Sampler(data,ANGLES).draw(force=0)
        expected = (h*h+v*v*np.sin(THETA)**2+sign*2*h*v*np.sin(THETA)*Z[3,0])/4
        np.testing.assert_allclose([q[0],old,q0[0]],[expected,.1875,.1875],atol=1.e-13,rtol=0.)
        print('  sign=%+d b=%s old=%.10f q[0]=%.10f new left mass=%.10f rho=%.9g' %
              (sign,np.array2string(b,precision=7),old,q[0],q[:2].sum(),rho))
    print('  q[0] difference %.12g' % (h*v*np.sin(THETA)*Z[3,0]))


def random_checks():
    rng = np.random.default_rng(79641)
    total = 0
    for m in range(2,8):
        D = 1 << m
        for _ in range(4):
            angles = rng.uniform(-1.,1.,4)
            theta = rng.uniform(-2.,2.)
            u,w = rng.normal(size=(2,D))
            w[0] = 0.
            norm = np.sqrt(u@u+w@w)
            u,w = u/norm,w/norm
            frame = dy.Frame(np.sqrt(rng.dirichlet(np.ones(D))))
            Z = mem.Compiled(m,*angles).Z
            xi = mem.emitted(m,*angles[:2])
            bounds(frame,u,w,Z,theta,xi,*angles[2:])
            total += 1
    print(total,'random normalized seed checks of overlap and residual bounds passed at 1e-12.')


if __name__ == '__main__':
    check_sweep()
    counterexample()
    random_checks()
    print('Uniform root. Counts exclude reference k=0. Outside is column squared norm off the original path.')
    print('n99 and n999 include the reference. All cells for m<=12, listed examples only at larger widths.')
    print(' m       D  tested   minDet  meanDet    maxDet minOutside meanOutside maxOutside smallestNonzero peakError')
    for m in [2,4,6,8,10,12,16,18]:
        columns(m,m<=12)
