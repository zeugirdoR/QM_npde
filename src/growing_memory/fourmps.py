"""X correlations of degree at most four for real rolling matrix product states.

solve(alpha,edges,chi) returns a pair (G,discarded). G indexes the empty set,
singletons in logical order and lexicographically ordered pairs of logical
sites, in that order. G[I,J] = <X_{I symmetric-difference J}>. discarded
contains the per-gate normalized squared Schmidt truncation weights.
Use python fourmps.py --verify for dense checks, --save for timed examples.
"""
from itertools import combinations
from pathlib import Path
import json, sys, time
import numpy as np
import all_mps as mps
import pair_scale as full
import pair_mps


def _through(P,a,b):
    """Apply the identity transfer to a stack of symmetric environments."""
    return a.T @ (P @ a) + b.T @ (P @ b)


def _flip(P,a,b):
    """Apply X transfer using symmetry of each real environment."""
    z=a.T @ (P @ b)
    return z+z.swapaxes(1,2)


def read(A):
    """Return all zero- through fourth-order moments of the represented state.

    Assumes the real, normalized, right-canonical MPS from all_mps.propagate,
    in physical order [0,N-1,...,1]. Split each string i<j<k<l after site
    j. At j, finish the left half (i,j) for all i<j and multiply by all
    suffix environments for (k,l), k>j. No triple environments are needed.
    Cost O(N^3 chi^3 + N^4 chi^2) and space O(N^2 chi^2 + N^4).
    """
    n=len(A)
    if n<1:raise ValueError('Require a nonempty state')
    K=1+n+n*(n-1)//2
    G=np.empty((K,K))
    G[0,0]=1.
    order=np.r_[0,np.arange(n-1,0,-1)].astype(int)
    single=order+1
    u,v=np.triu_indices(n,1)
    logical=np.zeros((n,n),int)
    logical[u,v]=logical[v,u]=np.arange(n+1,K)
    pair=logical[order[:,None],order]
    # Prefix at site j stores [] and [i] for i<j before inserting X_j.
    left=[np.ones((1,1,1))]
    sites=[(np.ascontiguousarray(z[:,0,:]),np.ascontiguousarray(z[:,1,:])) for z in A]
    for a,b in sites[:-1]:
        P=left[-1]
        left.append(np.concatenate((_through(P,a,b),_flip(P[:1],a,b))))
    # Suffix after j stores [], [k] and [k,l], k,l>j in physical order.
    R=np.ones((1,1,1))
    for j in range(n-1,-1,-1):
        a,b=sites[j]
        L=_flip(left.pop(),a,b)
        q=n-1-j
        G[0,single[j]]=G[single[j],0]=np.sum(L[0]*R[0])
        if j==0:break
        I=np.arange(j); U=np.arange(j+1,n)
        ix=pair[I,j]
        z=L[1:].reshape(j,-1) @ R.reshape(len(R),-1).T
        G[0,ix]=G[ix,0]=z[:,0]
        G[single[I],single[j]]=G[single[j],single[I]]=z[:,0]
        if q:
            # Three partitions of a triple into a singleton and a pair.
            w=z[:,1:q+1]
            P=pair[I[:,None],U]
            G[ix[:,None],single[U]]=G[single[U],ix[:,None]]=w
            G[P,single[j]]=G[single[j],P]=w
            G[single[I,None],pair[j,U]]=G[pair[j,U],single[I,None]]=w
        if q>=2:
            # Three partitions of a quadruple into two pairs.
            k,l=np.triu_indices(q,1);k+=j+1;l+=j+1
            w=z[:,q+1:]
            t=pair[k,l]
            G[ix[:,None],t]=G[t,ix[:,None]]=w
            p=pair[I[:,None],k];t=pair[j,l]
            G[p,t]=G[t,p]=w
            p=pair[I[:,None],l];t=pair[j,k]
            G[p,t]=G[t,p]=w
        if j==1:
            # Site zero only requires the identity suffix.
            R=np.eye(a.shape[0])[None]
            continue
        # Right-canonical suffix has identity for the empty insertion.
        T=np.empty((1+q+1+q*(q+1)//2,a.shape[0],a.shape[0]))
        T[0]=np.eye(a.shape[0])
        t=_flip(R[:q+1],a.T,b.T)
        T[1]=t[0];T[2+q:2+2*q]=t[1:]
        if q:
            # Chunk matrix products to bound temporary storage at large bonds.
            chunk=max(1,262144//max(a.shape)**2)
            for lo in range(1,1+q,chunk):
                hi=min(lo+chunk,1+q)
                T[lo+1:hi+1]=_through(R[lo:hi],a.T,b.T)
            for lo in range(q+1,len(R),chunk):
                hi=min(lo+chunk,len(R))
                T[lo+q+1:hi+q+1]=_through(R[lo:hi],a.T,b.T)
        R=T
    np.fill_diagonal(G,1.)
    # In intersecting sets, every repeated X cancels.
    for j in range(n):
        tok=np.r_[0:j,j+1:n]
        idx=pair[j,tok]
        G[single[j],idx]=G[idx,single[j]]=G[0,single[tok]]
        G[np.ix_(idx,idx)]=G[np.ix_(single[tok],single[tok])]
    return G


def solve(alpha,edges,chi):
    A,p=mps.propagate(alpha,edges,chi)
    return read(A),p


def reference(v):
    """Explicit X-basis signs for small dense test states only."""
    n=len(v).bit_length()-1
    s=1.-2.*((np.arange(len(v))[:,None]>>np.arange(n))&1)
    i,j=np.triu_indices(n,1)
    R=np.column_stack((np.ones(len(v)),s,s[:,i]*s[:,j]))
    return R.T @ (mps.xlaw(v)[:,None]*R)


def wide_check():
    """Verify a selection of entries by direct contraction at 78 sites."""
    n=78
    a,edges=full.parameters(n)
    A,p=mps.propagate(a,edges,8)
    G=read(A)
    order=[0]+list(range(n-1,0,-1))
    idx=[()]+[(j,) for j in range(n)]+list(combinations(range(n),2))
    rng=np.random.default_rng(3141592)
    err=0.
    for _ in range(128):
        i,j=rng.integers(len(idx),size=2)
        support=set(idx[i])^set(idx[j])
        v=np.ones((1,1))
        for site,T in zip(order,A):
            w=int(site in support)
            v=sum(T[:,r,:].T@v@T[:,r^w,:] for r in (0,1))
        err=max(err,float(abs(G[i,j]-v[0,0])))
    assert err<1.e-11 and np.isfinite(G).all() and np.array_equal(G,G.T)
    return dict(n=n,chi=8,entries=128,max_abs_vs_direct_contraction=err)


def verify():
    rng=np.random.default_rng(291723)
    errors=dict(exact=0.,truncated=0.,prior=0.)
    tests=0
    for n in range(2,14):
        for mode in ('strong','scaled'):
            a=rng.uniform(-.8,.8,n)
            edges=[(i,j,*rng.uniform(-.9,.9,2)) for i,j,_,_ in full.parameters(n)[1]]
            if mode=='scaled':
                edges=[(i,j,1.5/(n-1),.6/(n-1)) for i,j,_,_ in edges]
            true=reference(full.evolve(a,edges))
            for chi in (2,2**(n//2)):
                G,p=solve(a,edges,chi)
                _,q,v=pair_mps.solve(a,edges,chi,True)
                x,C,_=mps.solve(a,edges,chi)
                tests+=1
                if chi>=2**(n//2):
                    errors['exact']=max(errors['exact'],float(abs(G-true).max()))
                errors['prior']=max(errors['prior'],float(abs(G[0,1:n+1]-x).max()),
                                    float(abs(G[1:n+1,1:n+1]-C).max()))
                errors['truncated']=max(errors['truncated'],float(abs(G-reference(v)).max()))
                assert abs(p-q).max()<1e-12
                assert np.array_equal(G,G.T) and np.linalg.eigvalsh(G)[0]>-1e-10
                assert np.max(abs(true-G))<=2*np.sqrt(2)*mps.hellinger_bound(p)+1.e-11
    assert max(errors.values())<1.e-10
    return dict(tests=tests,max_abs=errors,wide=wide_check())


def bench(n,chi,ref,reps=3):
    a,edges=full.parameters(n)
    solve(a,edges,chi)
    timings=[]
    for _ in range(reps):
        t=time.perf_counter()
        A,p=mps.propagate(a,edges,chi)
        t1=time.perf_counter()
        G=read(A)
        t2=time.perf_counter()
        timings.append([1e3*(t2-t),1e3*(t1-t),1e3*(t2-t1)])
    total,gates,readout=np.median(timings,axis=0)
    return dict(n=n,chi=chi,total_ms=total,gates_ms=gates,readout_ms=readout,
                max_abs=None if ref is None else float(abs(G-ref).max()),
                sign_H_bound=mps.hellinger_bound(p),timings_ms=timings)


def report(t):
    print(t['protocol']);print(t['checks'])
    print('N bond total_ms gates_ms readout_ms max_abs_moment_error sign_H_bound')
    for r in t['rows']:
        print(r['n'],r['chi'],*['unavailable' if r[k] is None else '%.7g'%r[k]
              for k in ('total_ms','gates_ms','readout_ms','max_abs','sign_H_bound')])


if __name__=='__main__':
    path=Path('fourmps.json')
    if '--read' in sys.argv:report(json.loads(path.read_text()));sys.exit()
    tests=verify()
    if '--verify' in sys.argv:print(tests);sys.exit()
    rows=[]
    for n in (12,16,24,32):
        ref=reference(full.evolve(*full.parameters(n))) if n<=16 else None
        for chi in (4,8,16,32,64):
            rows.append(bench(n,chi,ref))
    data=dict(protocol='Strong synthetic inputs from pair_scale.parameters. Single BLAS thread. '
             'Median of three after warmup, through the fourth moment. Density synthesis '
             'and pilot excluded. Sign-law Hellinger bound of one is inconclusive.',
             checks=tests,rows=rows)
    report(data)
    if '--save' in sys.argv:path.write_text(json.dumps(data,indent=2)+'\n')
