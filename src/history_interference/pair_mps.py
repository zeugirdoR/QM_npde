"""Adjacent-site MPS implementation for the ordered complete exchange graph.

The rolling feature-site order starts [1,...,L,0]. Each pair update includes
a relabelling that places its visiting site on the far side of its neighbor.
Run python pair_mps.py --save > pair_mps.txt to record a new benchmark.
"""
import pair_scale as full
import numpy as np
from pathlib import Path
import time,sys,json

def center(A,old,new):
    """Move a mixed canonical center, preserving the state exactly."""
    for k in range(old,new):
        L,_,R=A[k].shape
        q,r=np.linalg.qr(A[k].reshape(-1,R))
        A[k]=q.reshape(L,2,-1)
        A[k+1]=np.tensordot(r,A[k+1],axes=1)
    for k in range(old,new,-1):
        L,_,R=A[k].shape
        q,r=np.linalg.qr(A[k].reshape(L,-1).T)
        A[k]=q.T.reshape(-1,2,R)
        A[k-1]=np.tensordot(A[k-1],r.T,axes=1)
    return new

def step(A,k,a,b,chi,right):
    """Rotate neighboring physical legs, swap, split and move center."""
    L,_,_=A[k].shape;R=A[k+1].shape[-1]
    v=np.tensordot(A[k],A[k+1],axes=1)
    full.rotate(v[:,0,0,:],v[:,1,1,:],a)
    full.rotate(v[:,0,1,:],v[:,1,0,:],b)
    u,s,h=np.linalg.svd(v.transpose(0,2,1,3).reshape(2*L,2*R),full_matrices=False)
    discarded=float(s[chi:]@s[chi:])
    s=s[:chi];s/=np.linalg.norm(s)
    u=u[:,:chi];h=h[:chi,:]
    if right:h=s[:,None]*h
    else:u=u*s
    A[k]=u.reshape(L,2,-1)
    A[k+1]=h.reshape(-1,2,R)
    return discarded

def solve(alpha,edges,chi,return_state=False):
    """Requires lexicographic leaf pairs then the hub visiting leaves 1..L."""
    L=len(alpha)-1
    A=[np.array([np.cos(a),np.sin(a)]).reshape(1,2,1) for a in np.roll(alpha,-1)]
    dropped=[];p=0;it=iter(edges)
    for i in range(1,L):
        p=center(A,p,0)
        for j in range(i+1,L+1):
            u,v,a,b=next(it);assert (u,v)==(i,j)
            dropped.append(step(A,p,a,b,chi,True));p+=1
    # Active order now [L,L-1,...,1,0]. Reverse site orientation for hub.
    p=center(A,p,L)
    for j in range(1,L+1):
        u,v,a,b=next(it);assert (u,v)==(0,j)
        p-=1
        dropped.append(step(A,p,a,-b,chi,False))
    assert p==0 and next(it,None) is None
    R=A[0][0]@A[0][0].T
    assert abs(np.trace(R)-1)<1e-10
    xz=np.array([2*R[0,1],R[0,0]-R[1,1]])
    if not return_state:return xz,np.array(dropped)
    # Final order is [0,L,...,1], so rotating its first leg to last
    # gives the ordinary computational ordering [L,...,1,0].
    y=A[0].reshape(2,-1)
    for B in A[1:]:y=(y@B.reshape(B.shape[0],-1)).reshape(-1,B.shape[2])
    return xz,np.array(dropped),y.reshape(2,-1).T.ravel()

def verify():
    rng=np.random.default_rng(63291)
    err=0.;count=0;tests=0
    for n in range(2,11):
        for rep in range(2):
            alp=rng.uniform(-1.1,1.1,n)
            edges=[(i,j,*rng.uniform(-1.,1.,2)) for i,j,a,b in full.parameters(n)[1]]
            y=full.evolve(alp,edges)
            z=full.bloch(y)
            for chi in [2,4,2**(n//2)]:
                w,d,x=solve(alp,edges,chi,True);tests+=1
                td=np.sqrt(max(0.,1-min(1.,float(y@x)**2)))
                assert td<=np.sqrt(d).sum()+3e-7
                assert .5*np.linalg.norm(z-w)<=td+3e-7
                if chi>=2**(n//2):
                    err=max(err,float(np.max(abs(x-y))),float(np.max(abs(z-w))))
                    count+=1
    assert err<1.e-11
    return dict(untruncated=count,tests=tests,max_abs_untruncated=err)

def bench(n,chi,reference,reps):
    a,edges=full.parameters(n)
    solve(a,edges,chi)
    times=[]
    for _ in range(reps):
        t=time.perf_counter_ns();z,d=solve(a,edges,chi);times.append((time.perf_counter_ns()-t)/1e6)
    return dict(N=n,chi=chi,median_ms=float(np.median(times)),times_ms=times,
                hub_xz=z.tolist(),sum_discarded_weight=float(d.sum()),
                trace_distance_bound=min(1.,float(np.sqrt(d).sum())),
                hub_trace_distance=float(.5*np.linalg.norm(z-reference)) if reference is not None else None)

def report(y):
    print(y['protocol']);print(y['checks'])
    print('N chi median_ms X Z hub_TD_to_exact conservative_TD_bound sum_discarded_weight')
    for r in y['rows']:
        print(r['N'],r['chi'],'%.4f'%r['median_ms'],*['%.7f'%z for z in r['hub_xz']],
              ('%.4g'%r['hub_trace_distance'] if r['hub_trace_distance'] is not None else 'unavailable'),
              '%.4g'%r['trace_distance_bound'],'%.4g'%r['sum_discarded_weight'])
if __name__=='__main__':
    path=Path('pair_mps.json')
    if '--read' in sys.argv:report(json.loads(path.read_text()));sys.exit()
    checks=verify()
    if '--verify' in sys.argv:print(checks);sys.exit()
    rows=[]
    for n in [13,17,20,32,48]:
        z=full.bloch(full.evolve(*full.parameters(n))) if n<=20 else None
        for chi in ([4,8,16,32,64,128] if n<=20 else [8,16,32,64]):
            if chi>2**(n//2):continue
            rows.append(bench(n,chi,z,3))
    out=dict(protocol='Strong synthetic edges from pair_scale.py, one CPU thread, median of three after warm-up. Timed MPS initialization and propagation to hub Bloch vector. The sum of discarded weights is a diagnostic. Only sum of their square roots, capped at one, bounds total trace distance. Above N=20 no exact reference is used.',checks=checks,rows=rows)
    report(out)
    if '--save' in sys.argv:path.write_text(json.dumps(out,indent=2)+'\n')
