"""Independent checks of the exchanges added after U and before inverse Haar.

Run OPENBLAS_NUM_THREADS=1 python3 -B il_structure.py > il_structure.txt.
The only compiled ingredient is the earlier history return used for one fitted
curve fold. Mixer actions, operator spectra and support calculations are direct.
"""
import json
import itertools
from pathlib import Path
import numpy as np
import dynamic as dy
import hm_graph
import memory as hm
import op
import signed

THETA = .015
STRONG = (.12,.12)
OTHER = (.47,-.63)
SELECTED = (.003,.001)


def pairs(m,i,shifted):
    """Packed address is (A << m) | B. Start each pair at active AB=01."""
    a = (i+int(shifted)) % m
    bit_a, bit_b = 1 << (m+a), 1 << i
    flip = (1 << a) if shifted else 0
    z = np.arange(1 << (2*m))
    lo = z[((z & bit_a) == 0) & ((z & bit_b) != 0)]
    return lo, lo ^ (bit_a | bit_b | flip)


def rotate(X, pair, t):
    lo,hi = pair
    a,b = X[lo],X[hi]
    c,s = np.cos(t),np.sin(t)
    X[lo],X[hi] = c*a-s*b, s*a+c*b


def sweep(X,m,shift,t):
    for i in range(m):
        rotate(X,pairs(m,i,shift),t)


def tv(p,q):
    return .5*np.sum(abs(p-q))


def observed(frame,X):
    D = len(frame.r)
    Y = frame.apply(X.reshape(D,D).T,inv=True).T
    probs = Y*Y
    assert abs(probs.sum()-1.) < 1.e-12
    return probs


def stale(P,p0):
    p = P.sum(0)
    assert np.max(np.where(p==0.,p0,0.)) < 1.e-14
    return P @ np.divide(p0,p,out=np.zeros_like(p),where=p>0.)


def run_marginals(frame,seed,angles,cycles,name):
    m = frame.m
    X = op.rotate(seed.T,THETA).T.copy().reshape(-1)
    P0 = observed(frame,X)
    A0,B0 = P0.sum(1),P0.sum(0)
    A,B = A0,B0
    print(name,'m',m,'angles',angles)
    print('C sweep   A_vs_prior   B_vs_prior   A_vs_start   B_vs_start   A_stale_B')
    for t in range(1,cycles+1):
        for sh,angle in enumerate(angles):
            sweep(X,m,sh,angle)
            P = observed(frame,X)
            a,b = P.sum(1),P.sum(0)
            print('%d %-7s %.10g %.10g %.10g %.10g %.10g' %
                  (t,'shifted' if sh else 'plain',tv(a,A),tv(b,B),tv(a,A0),tv(b,B0),tv(a,stale(P,B0))))
            A,B = a,b
    return X,P,B0


def witness():
    h,t = np.sqrt(.75),.5
    r = np.ones(4)/2
    F = dy.Frame(r)
    seed = np.zeros((4,4))
    seed[0,:2] = h,t
    b = F.apply(seed[0],inv=True)
    assert np.min(b)>0 and abs(b@b-1)<1.e-13
    print('Constructed positive data root',b,'uniform pilot. Source exchange inactive.')
    for a,z in (STRONG,(np.pi/4,np.pi/4)):
        X,P,B0 = run_marginals(F,seed,(a,z),1,'two-bit witness')
        c,s,d,f = np.cos(a),np.sin(a),np.cos(z),np.sin(z)
        Y = np.zeros((4,4))
        Y[0,0],Y[0,1],Y[2,2],Y[3,1],Y[1,0],Y[0,3] = h,t*c*d,t*c*f*d,t*c*f*f,t*s*d,-t*s*f
        np.testing.assert_allclose(X,Y.ravel(),atol=1.e-14,rtol=0.)
        print('B_start',B0,'B_final',P.sum(0))
        print('A_true ',P.sum(1),'A_stale',stale(P,B0))
        assert tv(P.sum(1),stale(P,B0))>2.e-4


def fitted():
    row = next(x for x in json.loads(Path('development.json').read_text())
               if (x['case'],x['n'],x['seed'])==('curve',4096,795365949))
    g,X,*_ = signed.data(row)
    unit = signed.split(g,X,folds=8)[0]
    data = hm.history(unit,op.P)
    Z = hm.compiled(data.m,*op.P[1:]).Z
    seed = data.w[:,None]*Z
    seed[0] = hm_graph.phase(data.m)*data.a
    frame = dy.Frame(data.r)
    print('Fitted fixture',row,'eight-fold first fold, theta',THETA,'history',op.P)
    print('Sum of squared nonreference amplitudes %.12g' % (data.w@data.w))
    np.testing.assert_allclose(observed(frame,op.rotate(seed.T,THETA).T).sum(1),
        op.evaluate(op.poly(data),THETA),rtol=0.,atol=1.e-12)
    for angles in (STRONG,OTHER,SELECTED):
        run_marginals(frame,seed,angles,4,'fitted curve')


def commutators():
    print('Frobenius norm of commutator divided by the Frobenius norm of identity')
    m = 3
    for a,b in (STRONG,OTHER,SELECTED):
        def act(first,second):
            X = np.eye(4**m)
            for s,i in (first,second):
                t = b if s else a
                if i is None:
                    sweep(X,m,s,t)
                else:
                    rotate(X,pairs(m,i,s),t)
            return X
        def norm(i,j):
            return np.linalg.norm(act(i,j)-act(j,i))/(1<<m)
        data = [norm(*pair) for pair in [((0,0),(0,1)),((0,0),(1,0)),((1,0),(1,1)),((0,None),(1,None))]]
        assert data[0]<1.e-13 and min(data[1:])>1.e-9
        print(a,b,'plain-neighbors, plain-shifted, consecutive-shifted, complete sweeps',data)


def chronological(M,m):
    """Group input and output A,B low half as rows, high half as columns."""
    d = 1 << (m//2)
    e = (1 << m)//d
    return M.reshape(e,d,e,d,e,d,e,d).transpose(1,3,5,7,0,2,4,6).reshape(d**4,e**4)


def operator_checks():
    print('Operator spectra for the joint mixer alone, Frobenius normalized.')
    print('m alpha beta C rank_above_1e-12 inverse_purity rank999 lost_at_16')
    peak = 0.
    for m in (2,3,4,5):
        D = 1 << m
        for a,b in (STRONG,OTHER,SELECTED):
            X = np.eye(D*D)
            c = np.cos(b)
            g = np.array([(1+c)/2,(1-c)/2,np.sin(b)/2,np.sin(b)/2])**2
            predicted = np.sort(np.outer(g,g).ravel())[::-1]
            for k in range(1,5):
                sweep(X,m,0,a)
                sweep(X,m,1,b)
                s = np.linalg.svd(chronological(X,m)/D,compute_uv=False)
                p = s*s
                assert abs(p.sum()-1)<1.e-12
                if k==1:
                    peak = max(peak,np.max(abs(p[:16]-predicted)),np.sum(p[16:]))
                print(m,a,b,k,np.count_nonzero(s>1.e-12),'%.10g' % (1/(p@p)),
                      np.searchsorted(np.cumsum(p),.999)+1,'%.10g' % sum(p[16:]))
    assert peak<2.e-13
    print('One-cycle exact squared Schmidt formula, maximum error %.4g' % peak)


def signed_permutation():
    """Binary action on computational-basis labels for both angles pi/2."""
    print('GF(2) direction ranks at quarter-turn exchanges. Both ranks must equal 2C before saturation.')
    tests = 0
    for m in range(4,65):
        n = m//2
        A = [1 << i for i in range(m)]
        B = [1 << (m+i) for i in range(m)]
        left = ((1 << n)-1)*((1 << m)+1)
        ranks = []
        for C in range(1,n+1):
            A,B = B,A
            for i in range(m):
                j = (i+1) % m
                B[j] ^= A[j]^B[i]
                A[j],B[i] = B[i],A[j]
            pair = (hm_graph.rank2(x & left for x in A[n:]+B[n:]),
                    hm_graph.rank2(x & ~left for x in A[:n]+B[:n]))
            ranks.append(pair)
            if C<n:
                assert pair == (2*C,2*C)
                tests += 1
        if m in (4,6,8,10,12,16,20):
            print('m',m,'pairs L to R, R to L for C=1..floor(m/2)',ranks)
    print('Pre-saturation binary rank checks, all m=4..64:',tests)


def support():
    print('Initial basis |A=0,B=1>. Both angles .12. Counts before final inverse Haar.')
    print('m C reach_bound certified_nonzero abs_above_1e-12 rank999 largest_probability')
    for m in (2,4,6,8):
        N = 4**m
        X = np.zeros(N)
        X[1] = 1.
        symbolic = X.astype(int).astype(object)
        reachable = X.astype(bool)
        gate_pairs = [pairs(m,i,sh) for sh in range(2) for i in range(m)]
        for k in range(1,max(5,m+1)):
            for lo,hi in gate_pairs:
                rotate(X,(lo,hi),.12)
                both = reachable[lo] | reachable[hi]
                reachable[lo],reachable[hi] = both,both
                # Evaluate the amplitude polynomial at cos=-3/5, sin=4/5.
                # Scale every entry by 5 per gate, keeping exact Python integers.
                u,v = symbolic[lo],symbolic[hi]
                symbolic *= 5
                symbolic[lo],symbolic[hi] = -3*u-4*v,4*u-3*v
            if k==1:
                assert np.count_nonzero(reachable)==m+3
            lower = np.count_nonzero(symbolic)
            upper = np.count_nonzero(reachable)
            assert lower<=upper<=N-2 and abs(X@X-1)<1.e-12
            if k in (1,2,3,4,m):
                p = np.sort(X**2)[::-1]
                print(m,k,upper,lower,np.count_nonzero(abs(X)>1.e-12),
                      np.searchsorted(np.cumsum(p),.999)+1,'%.10g' % p[0])


if __name__=='__main__':
    np.set_printoptions(precision=10,suppress=True)
    witness()
    fitted()
    commutators()
    operator_checks()
    signed_permutation()
    support()
