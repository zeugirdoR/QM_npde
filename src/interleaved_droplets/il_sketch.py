"""Approximate all A cells after interleaved exchange. See IL_SKETCH.md.

Retain the reference row exactly, truncate only the incoming excited B columns,
then apply the exchange ring to sparse random B probes. No dense joint matrix
is used by the simulator. The checks at the end use independent dense matrices.
"""
from dataclasses import dataclass
from itertools import product
from math import comb
from time import perf_counter

import numpy as np
import op
import op_sketch as sk


@dataclass
class Prepared:
    r: np.ndarray
    u: np.ndarray
    ids: list
    columns: list
    tail: float
    tables: tuple

    @property
    def m(self):
        return len(self.r).bit_length()-1

    @property
    def distance(self):
        # H <= sqrt(1-sqrt(1-tail)), written stably near zero.
        return np.sqrt(self.tail/(1.+np.sqrt(max(0., 1.-self.tail))))


def prepare(r, w, b, u, gamma, eta, theta, max_weight=2):
    """Precompute the retained terms after U. b=P*xi and u=P*a are already signed.

    max_weight=-1 uses only the reference. Values >=m retain every column.
    The returned tail is the exact discarded squared norm, up to roundoff.
    """
    r, w, b, u = (np.asarray(x, dtype=float) for x in (r, w, b, u))
    D = len(r)
    m = sk._width(D)
    if m < 2 or any(x.shape != (D,) or not np.isfinite(x).all() for x in (r,w,b,u)):
        raise ValueError("Use equal finite vectors of length 2**m with m>=2")
    if min(r) < 0. or max(abs(w[0]), abs(r@r-1.), abs(b@b-1.), abs(w@w+u@u-1.)) > 1.e-10:
        raise ValueError("Inconsistent root, zero address or normalization")
    ids = [i for i in range(D) if i.bit_count() <= max_weight]
    retained = []
    total = 0.
    for y in ids:
        v = w*op.column(b, gamma, eta, y)
        v[0] = 0.
        total += v@v
        retained.append(op.rotate(v, theta))
    tail = max(0., min(1., float(w@w-total)))
    if len(ids) == D:
        tail = 0.
    return Prepared(r, u, ids, retained, tail, sk._tables(r))


def _one_cycle(alpha, bridge):
    """Two site cores, each with axes [incoming link, outgoing link, out, in].

    Site addresses are 2*A+B. An edge label is 2*B_out+B_in on its left site.
    The edge's right factor operates on the next A and its spectator B.
    """
    plain = np.eye(4)
    c, s = np.cos(alpha), np.sin(alpha)
    plain[1:3, 1:3] = np.array([[c,-s],[s,c]])
    first = np.zeros((4,4,4,4))
    left, right = np.zeros((4,4,4)), np.zeros((4,4,4))
    for i, j, a, t in product(range(2), repeat=4):
        # dyad |i><j| on the left B, with the A bit untouched
        edge = 2*i+j
        if t == 0:
            left[edge, 2*a+i, 2*a+j] = 1.
        if i == j:
            right[edge, 2*a+t, 2*a+t] = 1. if a == j else np.cos(bridge)
        elif a != j:
            # B changes to the old A. The next site's spectator flips.
            right[edge, 2*j+1-t, 2*a+t] = (1.-2.*a)*np.sin(bridge)
    rest = np.zeros_like(first)
    for h, k in product(range(4), repeat=2):
        first[h,k] = right[h] @ left[k] @ plain
        rest[h,k] = left[k] @ right[h] @ plain
    return first, rest


def _compose(site, cycles):
    core = np.eye(4)[None, None]
    for _ in range(cycles):
        m = len(core)
        core = np.einsum('abij,cdjk->acbdik', site, core).reshape(4*m,4*m,4,4)
    k = len(core)
    return core.reshape(k,k,2,2,2,2)


class Ring:
    """Operator for the repeated sweeps. U(theta) was already applied in prepare."""
    def __init__(self, alpha, bridge, cycles, wrap_batch=1):
        if cycles < 0 or int(cycles) != cycles or wrap_batch < 1:
            raise ValueError("Use nonnegative integer cycles and positive wrap_batch")
        self.K = 4**int(cycles)
        self.chunk = min(int(wrap_batch), self.K)
        self.site = [_compose(site, int(cycles)) for site in _one_cycle(alpha, bridge)]

    def term(self, vector, fixed_b, train):
        """Project one separable term. fixed_b=None means A=0 and arbitrary B.

        Otherwise the input is the arbitrary A amplitude vector times |fixed_b>.
        """
        K, D = self.K, len(vector)
        result = np.zeros(D)
        for start in range(0, K, self.chunk):
            wrap = np.arange(start, min(start+self.chunk, K))
            B = len(wrap)
            work = np.zeros((1,B,K,D))
            work[0,np.arange(B),wrap] = vector
            for i, (bucket, sign, outgoing) in enumerate(train):
                # Array indices are probe, wrap, link, high input, site bit, low output.
                L, H, rank = 1 << i, D >> (i+1), len(bucket)
                source = work.reshape(rank,B,K,H,2,L).transpose(2,4,0,1,3,5).reshape(2*K,-1)
                new = np.zeros((outgoing,B,K,H,2,L))
                T = self.site[int(i>0)]
                for y in (0,1):
                    if fixed_b is None:
                        A = T[:,:,:,y,0,:]
                    else:
                        A = T[:,:,:,y,:,(fixed_b>>i)&1]
                    mat = A.transpose(1,2,0,3).reshape(2*K,2*K)
                    piece = (mat @ source).reshape(K,2,rank,B,H,L).transpose(2,3,0,4,1,5)
                    for j in range(rank):
                        new[bucket[j,y]] += sign[j,y]*piece[j]
                work = new.reshape(outgoing,B,K,D)
            result += work[0,np.arange(B),wrap].sum(0)
        return result

    def project(self, prepared, train):
        """Return the unnormalized retained joint amplitude times one B probe."""
        if len(train) != prepared.m:
            raise ValueError("Inconsistent probe width")
        total = self.term(prepared.u, None, train)
        for j, v in zip(prepared.ids, prepared.columns):
            total += self.term(v, j, train)
        # All terms were added coherently before the inverse Haar and squaring.
        return sk._inverse(total, prepared.tables)


def _trains(m, rank, samples, rng, orthogonal):
    if not orthogonal:
        for _ in range(samples):
            yield sk.probe(m, rank, rng)
        return
    # Multiplying the signs on bit-one transitions appends a Walsh character.
    # For the complete basis any fixed diagonal mask suffices, even rank one.
    base = sk.probe(m, 1 if samples == 1 << m else rank, rng)
    for label in rng.choice(1 << m, samples, replace=False):
        yield [(bucket, sign*np.array([1., 1.-2.*((label >> i)&1)]), outgoing)
               for i, (bucket, sign, outgoing) in enumerate(base)]


def estimate(prepared, alpha, bridge, cycles, samples, seed=23, rank=None, wrap_batch=1,
             orthogonal=False):
    """Approximate the A marginal. Return a normalized law and an RMS H bound."""
    if samples < 1 or int(samples) != samples or (orthogonal and samples > len(prepared.r)):
        raise ValueError("Need a positive integer sample count")
    if prepared.tail >= 1.:
        return prepared.r**2, 1.
    m = prepared.m
    rank = 2*m if rank is None else rank
    K = sk.moment_bound(m, rank)
    rng = np.random.default_rng(seed)
    ring = Ring(alpha, bridge, cycles, wrap_batch)
    total = np.zeros_like(prepared.r)
    for train in _trains(m, rank, int(samples), rng, orthogonal):
        vec = ring.project(prepared, train)
        total += vec*vec
    law = total/total.sum() if total.sum()>0. else prepared.r**2
    correction = (len(law)-samples)/(len(law)-1) if orthogonal else 1.
    return law, min(1., prepared.distance+np.sqrt(correction*(K-1.)/samples))


def _synthetic(m, rng, mass=.13):
    import hm_graph
    from hm_fast import _dense_chain
    D = 1 << m
    r = rng.uniform(.1,1.,D)
    if m > 2:
        r[:D//4] = 0.
    r /= np.linalg.norm(r)
    w, u = rng.normal(size=(2,D))
    w[0] = 0.
    w *= np.sqrt(mass)/np.linalg.norm(w)
    u *= np.sqrt(1.-mass)/np.linalg.norm(u)
    b = hm_graph.phase(m)*_dense_chain(m,*op.P[1:3])[:,0]
    return r,w,b,u


def _dense(args, gamma, eta, theta, weight, alpha, bridge, cycles):
    import il_gates, op_gates
    from hm_fast import _dense_chain, _dense_haar
    r,w,b,u = args
    D = len(r)
    m = D.bit_length()-1
    ix = np.arange(D)
    H = np.array([1-2*(j.bit_count()&1) for j in ix])[ix[:,None]&ix]
    Z = H*((H*b)@_dense_chain(m, gamma, eta))
    X = w[:,None]*Z
    X[0] = u
    A, B = _dense_haar(r).T, sum(op_gates._operators(D,theta))
    def apply(M):
        return A @ il_gates._direct(B@M, alpha, bridge, cycles)
    full = apply(X)
    X[1:, [j for j in ix if j.bit_count()>weight]] = 0.
    return full, apply(X)


def _H(q,p):
    return np.linalg.norm(np.sqrt(q)-np.sqrt(p))/np.sqrt(2.)


def _check():
    rng = np.random.default_rng(572025)
    err = np.zeros(4)
    n = 0
    for m in (2,3,4,5):
        args = _synthetic(m,rng)
        for cycles in (0,1,2):
            gamma,eta,theta,alpha,bridge = rng.uniform(-.9,.9,5)
            ring = Ring(alpha, bridge, cycles, wrap_batch=16)
            for cut in (-1,0,1,2,m):
                prepared = prepare(*args,gamma,eta,theta,cut)
                J,M = _dense(args,gamma,eta,theta,cut,alpha,bridge,cycles)
                q, p = (J*J).sum(1), (M*M).sum(1)
                d = _H(q,p/p.sum())
                assert d <= prepared.distance+1.e-11
                train = sk.probe(m,2*m,rng)
                t = sk.vector(train)
                y = ring.project(prepared,train)
                e = [abs((1.-p.sum())-prepared.tail),
                     abs(np.sum((J-M)**2)-prepared.tail),
                     abs(np.sum(M*(J-M))), np.max(abs(y-M@t))]
                err = np.maximum(err,e)
                n += 1
    assert np.max(err) < 1.e-11
    print("Dense verification using independent pair rotations. Seed 572025.")
    print(f"{n} comparisons at m=2..5, cycles=0,1,2 and cutoffs -1,0,1,2,m.")
    print("Maximum absolute errors")
    for name, val in zip(("retained mass","orthogonal lost mass","retained/discarded overlap","projected amplitudes"),err):
        print(f"  {name:30s} {val:.6e}")
    print("Every exact truncated law met the stated Hellinger bound.")


def _budget():
    rng = np.random.default_rng(2079)
    m = 4
    args = _synthetic(m,rng,.08)
    g,e,t,alpha,bridge = -.075,1.7,.43,.39,-.51
    prepared = prepare(*args,g,e,t,1)
    n, rank, seed = 8, 2*m, 3731
    print("Same retained columns and exactly the same eight probes across cycle counts.")
    print("Times are single-process illustrations for this Python implementation, no speed claims.")
    print("cycles  ring_bond  H_trunc    H_bound    H_sketch   H_total    max_law_err    seconds")
    for cycles in (0,1,2):
        J,M = _dense(args,g,e,t,1,alpha,bridge,cycles)
        q, p = (J*J).sum(1), (M*M).sum(1)
        p /= p.sum()
        stream = np.random.default_rng(seed)
        raw = sum((M@sk.vector(sk.probe(m,rank,stream)))**2 for _ in range(n))
        start = perf_counter()
        law, _ = estimate(prepared,alpha,bridge,cycles,n,seed=seed,rank=rank,wrap_batch=4)
        elapsed = perf_counter()-start
        diff = max(abs(law-raw/raw.sum()))
        assert diff < 1.e-11
        print(f"{cycles:6d} {4**cycles:10d} {_H(q,p):10.6f} {prepared.distance:10.6f}"
              f" {_H(p,law):10.6f} {_H(q,law):10.6f} {diff:13.5e} {elapsed:10.5f}")
    print("Orthogonal Walsh probes on the same retained state. Full basis uses rank one.")
    print("cycles  8-of-16_H_vs_retained  16-of-16_max_error_vs_retained")
    for cycles in (0,1,2):
        _,M = _dense(args,g,e,t,1,alpha,bridge,cycles)
        p = (M*M).sum(1)
        p /= p.sum()
        half, _ = estimate(prepared,alpha,bridge,cycles,8,seed,rank,4,orthogonal=True)
        full, bound = estimate(prepared,alpha,bridge,cycles,16,seed,rank,4,orthogonal=True)
        assert max(abs(full-p)) < 1.e-11 and bound == prepared.distance
        print(f"{cycles:6d} { _H(p,half):21.8f} {max(abs(full-p)):30.6e}")


def _coverage():
    import memory, hm_graph, signed, study
    row = next(a for a in study.read('development.json')
               if a['case']=='chain' and a['n']==65536 and a['seed']==796427389)
    X = memory.history(signed.data(row)[-1][0],op.P)
    b = memory.emitted(X.m,*op.P[1:3])
    u = hm_graph.phase(X.m)*X.a
    print("Certified truncation only. No random-probe error or final inference risk included.")
    print(f"Development chain, observations=65536, seed=796427389, first half, D={len(X.r)}, W2={X.w@X.w:.7g}.")
    print("max_weight columns  lost_mass       H_bound")
    for weight in (-1,0,1,2):
        P = prepare(X.r,X.w,b,u,*op.P[3:],.015,weight)
        assert len(P.ids)==sum(comb(X.m,j) for j in range(weight+1))
        print(f"{weight:10d} {len(P.ids):7d} {P.tail:13.6e} {P.distance:13.6e}")


if __name__ == '__main__':
    _check()
    _budget()
    _coverage()
