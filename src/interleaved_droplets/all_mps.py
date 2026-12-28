"""All-site X and XX readouts of a rolling real matrix-product state.

Use python all_mps.py --verify for small reference tests, --read for the
bundled scaling benchmarks, or --save to regenerate the JSON snapshot.
"""
from pathlib import Path
from itertools import product
import sys,json,time
import pair_scale as full
import pair_mps as mps
import numpy as np

def propagate(alpha,edges,chi):
    """Right-canonical tensors, site order [0,L,...,1], normalized at site 0."""
    if len(alpha)<1 or chi<1:raise ValueError('Need positive width and bond')
    L=len(alpha)-1
    A=[np.array([np.cos(a),np.sin(a)]).reshape(1,2,1) for a in np.roll(alpha,-1)]
    dropped=[];p=0;it=iter(edges)
    for i in range(1,L):
        p=mps.center(A,p,0)
        for j in range(i+1,L+1):
            u,v,a,b=next(it)
            if (u,v)!=(i,j):raise ValueError('Expected lexicographic leaf pairs')
            dropped.append(mps.step(A,p,a,b,chi,True));p+=1
    p=mps.center(A,p,L)
    for j in range(1,L+1):
        u,v,a,b=next(it)
        if (u,v)!=(0,j):raise ValueError('Expected hub visiting leaves in order')
        p-=1
        dropped.append(mps.step(A,p,a,-b,chi,False))
    if p or next(it,None) is not None:raise ValueError('Unexpected extra edges')
    return A,np.asarray(dropped)

def read(A,pairwise=True):
    """Contract all first moments and all second moments in a single sweep.

    The first prefix holds no insertion. Prefix k+1 inserts X at site k.
    The right suffix contracts to identity because site zero is the center.
    Work O(N^2 chi^3) or O(N chi^3) for only local means, memory O(N chi^2+N^2).
    Returns moments in logical site order, hub first.
    """
    n=len(A);order=np.r_[0,np.arange(n-1,0,-1)].astype(int)
    x=np.empty(n);C=np.eye(n) if pairwise else None
    prefixes=np.ones((1,1,1))
    for j,site in enumerate(A):
        a,b=site[:,0,:],site[:,1,:]
        # Every running prefix is real symmetric. The two X terms coincide.
        values=2*np.einsum('nij,ij->n',prefixes,a@b.T)
        x[order[j]]=values[0]
        if pairwise:
            C[order[j],order[:j]]=values[1:]
            C[order[:j],order[j]]=values[1:]
        if j==n-1:break
        shape=(len(prefixes)+int(pairwise),a.shape[1],a.shape[1])
        tmp=np.empty(shape)
        tmp[:len(prefixes)]=a.T@(prefixes@a)+b.T@(prefixes@b)
        if pairwise:
            z=a.T@prefixes[0]@b
            tmp[-1]=z+z.T
        prefixes=tmp
    return x,C

def solve(alpha,edges,chi):
    """Return x[i]=<X_i>, XX[i,j]=<X_i X_j>, and per-gate discarded weights."""
    A,p=propagate(alpha,edges,chi)
    x,xx=read(A)
    return x,xx,p

def solve_local(alpha,edges,chi):
    A,p=propagate(alpha,edges,chi)
    return read(A,False)[0],p

def hellinger_bound(p):
    """Bound H of the full joint law or any common stochastic postprocessing."""
    p=np.clip(p,0.,1.)
    return min(1.,float(np.sum(np.sqrt(p/(1.+np.sqrt(1.-p))))))

def dense_moments(v):
    """Explicit independent dense calculation using X_i as a bit flip."""
    n=len(v).bit_length()-1
    flips=np.empty((n,len(v)))
    for j in range(n):
        flips[j].reshape(-1,2,1<<j)[:]=v.reshape(-1,2,1<<j)[:,::-1]
    return flips@v,flips@flips.T

def dephased(alpha,edges):
    """Independent ± pulse signs, real product input and no revisited pairs."""
    x=np.sin(2*np.asarray(alpha));seen=set()
    for i,j,a,b in edges:
        key=(min(i,j),max(i,j))
        if key in seen:raise ValueError('A pair occurs more than once')
        seen.add(key)
        x[i]*=np.cos(a+b);x[j]*=np.cos(a-b)
    xx=np.outer(x,x);np.fill_diagonal(xx,1.)
    return x,xx

def xlaw(v):
    """Joint X law by the Walsh transform, little-endian bit ordering."""
    y=v.copy()
    for j in range(len(v).bit_length()-1):
        z=y.reshape(-1,2,1<<j);a=z[:,0].copy();b=z[:,1].copy()
        z[:,0]=a+b;z[:,1]=a-b
    return y*y/len(y)

def check_sign_law():
    """Complete-graph order matters for the higher sign-averaged moments.

    On a fixed support of X/Y letters the channel can only scale, or
    mix XX with YY. A nontrivial X-only -> X-only path would need the
    smallest leaf with any flip to flip back. Its larger partners are
    still X at the moment it meets them. The hub has interacted only
    with smaller inactive leaves at its encounter with that leaf. No
    partner can supply the second Y needed. Thus only unchanged paths
    contribute, and their factors multiply over sites. Assumes this
    precise order and initially real product inputs.
    """
    rng=np.random.default_rng(200)
    err=0.;count=0
    for n in (3,4,5):
        a=rng.uniform(-1.3,1.3,n)
        edges=[(i,j,*rng.uniform(-1.,1.,2)) for i,j,_,_ in full.parameters(n)[1]]
        x,_=dephased(a,edges);q=np.zeros(2**n)
        for signs in product((-1,1),repeat=len(edges)):
            v=full.evolve(a,[(i,j,g*h,g*k) for (i,j,h,k),g in zip(edges,signs)])
            q+=xlaw(v)/(2**len(edges));count+=1
        z=np.arange(2**n)
        p=np.prod((1+x*(1-2*((z[:,None]>>np.arange(n))&1)))/2,1)
        err=max(err,float(np.max(abs(q-p))))
    assert err<1.e-12
    return dict(settings=count,max_abs=err)

def verify():
    rng=np.random.default_rng(54120936)
    errors=dict(exact=0.,truncated=0.,local=0.,dephased=0.)
    tests=0
    for n in range(2,14):
        for case in ('strong','fit'):
            if case=='strong':
                alpha=rng.uniform(-.8,.8,n)
                edges=[(i,j,*rng.uniform(-.9,.9,2)) for i,j,a,b in full.parameters(n)[1]]
            else:
                alpha=rng.uniform(.001,.025,n);a=2*np.linalg.norm(np.sin(alpha))/np.sqrt(n*(n-1))
                edges=[(i,j,a,-.7/(n-1)) for i,j,_,_ in full.parameters(n)[1]]
            v=full.evolve(alpha,edges)
            x,xx=dense_moments(v)
            for chi in (2,2**(n//2)):
                tests+=1
                y,yy,p=solve(alpha,edges,chi)
                if chi>=2**(n//2):
                    errors['exact']=max(errors['exact'],float(abs(x-y).max()),float(abs(xx-yy).max()))
                _,q,w=mps.solve(alpha,edges,chi,True)
                z,zz=dense_moments(w)
                errors['truncated']=max(errors['truncated'],float(abs(z-y).max()),float(abs(zz-yy).max()),float(abs(p-q).max()))
                errors['local']=max(errors['local'],float(abs(solve_local(alpha,edges,chi)[0]-y).max()))
                assert np.linalg.norm(w-v)/np.sqrt(2.)<=hellinger_bound(p)+1e-11
                assert np.linalg.eigvalsh(yy-np.outer(y,y))[0]>-1e-11
    count=0
    for n in range(2,5):
        for _ in range(3):
            alpha=rng.uniform(-.7,.7,n)
            edges=[(i,j,*rng.uniform(-1.8,1.8,2)) for i,j,a,b in full.parameters(n)[1]]
            x,xx=dephased(alpha,edges);u=np.zeros_like(x);uu=np.zeros_like(xx)
            for signs in product((1,-1),repeat=len(edges)):
                f,F=dense_moments(full.evolve(alpha,[(i,j,h*a,h*b) for (i,j,a,b),h in zip(edges,signs)]))
                u+=f/(2**len(edges));uu+=F/(2**len(edges));count+=1
            errors['dephased']=max(errors['dephased'],float(abs(x-u).max()),float(abs(xx-uu).max()))
    assert max(errors.values())<1e-11
    return dict(dense_tests=tests,sign_programs=count,max_abs=errors,joint_sign_law=check_sign_law())

def bench(n,chi,truth,reps=3):
    alpha,edges=full.parameters(n)
    solve(alpha,edges,chi)
    prop=[];measure=[];both=[]
    for _ in range(reps):
        start=time.perf_counter_ns()
        A,p=propagate(alpha,edges,chi)
        mid=time.perf_counter_ns()
        x,xx=read(A)
        finish=time.perf_counter_ns()
        prop.append((mid-start)*1e-6);measure.append((finish-mid)*1e-6);both.append((finish-start)*1e-6)
    return dict(n=n,chi=chi,total_ms=float(np.median(both)),gates_ms=float(np.median(prop)),readout_ms=float(np.median(measure)),
                err_X=None if truth is None else float(np.max(abs(x-truth[0]))),
                err_XX=None if truth is None else float(np.max(abs(xx-truth[1]))),
                H_bound=hellinger_bound(p),trials_ms=both)
def report(r):
    print(r['protocol']);print(r['checks'])
    print('N bond median_total_ms median_gates_ms median_readout_ms max_X_error max_XX_error H_bound')
    for t in r['rows']:
        print(t['n'],t['chi'],*[('unavailable' if t[k] is None else '%.6g'%t[k]) for k in ('total_ms','gates_ms','readout_ms','err_X','err_XX','H_bound')])
if __name__=='__main__':
    path=Path('all_mps.json')
    if '--read' in sys.argv:report(json.loads(path.read_text()));sys.exit()
    tests=verify()
    if '--verify' in sys.argv:print(tests);sys.exit()
    rows=[]
    for n in [13,20,32,48]:
        truth=dense_moments(full.evolve(*full.parameters(n))) if n<=20 else None
        for chi in ([4,8,16,32,64] if n!=20 else [4,8,16,32,64,128]):
            rows.append(bench(n,chi,truth))
    out=dict(protocol='Strong synthetic nonuniform complete graph, one BLAS thread. Median of three after warmup, timing initialization, propagation and all X and XX moments. No density fitting or device time. Dense reference through 20 sites. Bound concerns joint X sampling and stochastic readouts, not arbitrary nonlinear functions of moments. A bound of one is inconclusive.',checks=tests,rows=rows)
    report(out)
    if '--save' in sys.argv:path.write_text(json.dumps(out,indent=2)+'\n')
