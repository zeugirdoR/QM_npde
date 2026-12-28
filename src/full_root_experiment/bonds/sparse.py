"""MPS lower bounds for nonnegative empirical roots, even allowing arbitrary phases in a competing state."""
from itertools import combinations,islice
from math import comb,log2,sqrt,ceil
from pathlib import Path
import json
import numpy as np

def projected_singletons(values):
    # Which entries are seen only once in each row?
    order=np.argsort(values,axis=1)
    diff=np.diff(np.take_along_axis(values,order,axis=1),axis=1)!=0
    iso=np.ones_like(order,dtype=bool)
    iso[:,1:] &= diff; iso[:,:-1] &=diff
    out=np.zeros_like(iso);np.put_along_axis(out,order,iso,axis=1)
    return out

def exhaustive(ids,L):
    # Each balanced bipartition is checked once by placing bit 0 on the left.
    it=combinations(range(1,L),L//2-1);tot=0;s=len(ids);witness=None
    while rows:=list(islice(it,2048)):
        masks=1+np.sum(1<<np.asarray(rows,dtype=np.int64),axis=1)
        left=projected_singletons(ids[None,:]&masks[:,None])
        right=projected_singletons(ids[None,:]&(~masks[:,None]))
        counts=(left&right).sum(1);u=counts.argmin()
        if counts[u]<s:s=int(counts[u]);witness=int(masks[u])
        tot+=len(rows)
    assert tot==comb(L,L//2)//2
    return dict(cuts=tot,s=int(s),witness=witness)

def tail(L,m,bound_bits=50):
    a=L//3
    for r in range(1,m):
        log2bound=L+log2(comb(m,r))+r*(log2(m-1)-a)
        if log2bound<=-bound_bits:
            return dict(r=r,min_side=a,s=max(0,m-4*(r-1)),log2_failure=log2bound)
    raise ValueError('Increase the number of bits.')

def rank_bound(c,m,L,s,alpha,eps):
    # c are counts on the m distinct population sites. Mixing weight alpha goes to uniform.
    M=2**L;q=(1.-alpha)*c/c.sum()+alpha/M
    # Off-diagonal floor in any matched s by s block.
    eta=sqrt(s*(s-1)*alpha/M)
    delta=sqrt(2*eps**2-eps**4)
    allowed=(delta+eta)**2
    drop=int(np.searchsorted(np.cumsum(np.sort(q)),allowed+1.e-13,side='right'))
    h2=1-float(np.sqrt(q/m).sum())
    gap=1-float((M-m)*(sqrt(alpha)/M)+np.sqrt(q/float(M)).sum())
    return dict(uniform_mix=alpha,epsilon=eps,discarded_mass_budget=allowed,
                min_bond=max(0,s-drop),H_to_sparse=sqrt(max(0,h2)),H_to_uniform=sqrt(max(0,gap)))

def sample(L,m,reps,seed,cuts=False):
    rng=np.random.default_rng(seed)
    words=rng.integers(256,size=(m,(L+7)//8),dtype=np.uint8)
    bits=np.unpackbits(words,axis=1)[:,:L]
    assert len(np.unique(bits,axis=0))==m
    # iid draws from the latent uniform m-cell codebook. Within-cell coordinates are
    # integrated exactly; testing the high bits only needs the latent word labels.
    training=rng.integers(m,size=m*reps)
    _,obs=np.unique(training,return_counts=True)
    assert len(obs)==m
    s=exhaustive(bits @ (1<<np.arange(L)),L) if cuts else tail(L,m)
    result=dict(bits=L,m=m,N=len(training),seed=seed,min_count=int(min(obs)),
                max_count=int(max(obs)),cut=s,
                fits=[rank_bound(obs,m,L,s['s'],a,.05) for a in [0.,1./(len(training)+1),.01,.50,.9999]])
    # Verify the proof at the explicit worst cut with an arbitrary phase choice.
    if cuts:
        ids=bits @ (1<<np.arange(L));mask=s['witness'];i=ids&mask;j=ids&~mask
        ii=projected_singletons(i[None,:])[0];jj=projected_singletons(j[None,:])[0]
        z=np.flatnonzero(ii&jj);assert len(z)==s['s']
        t=np.zeros((1<<(L//2),)*2)
        li=np.flatnonzero([(mask>>a)&1 for a in range(L)])
        ri=np.flatnonzero([not((mask>>a)&1) for a in range(L)])
        u,v=[bits[:,ix]@(1<<np.arange(len(ix))) for ix in [li,ri]]
        t[u,v]=obs/len(training)
        block=t[np.ix_(u[z],v[z])]
        assert np.array_equal(block,np.diag(obs[z]/len(training)))
        phase=np.exp(2j*np.pi*rng.random(block.shape))
        for rec in result['fits']:
            a=rec['uniform_mix'];A=np.sqrt((1-a)*block+a/(2**L))*phase
            sv=np.linalg.svd(A,compute_uv=False);x=rec['min_bond']
            if x>0:assert (sv[x-1:]**2).sum()>2*.05**2-.05**4
        # Classical equality of draw-with-replacement and the full empirical table.
        assert np.array_equal(np.bincount(training,minlength=m),obs)
    return result

def main():
    out=[sample(20,64,64,73188,True),sample(96,65536,64,73189)]
    for v in out:
        print('bits',v['bits'],'support',v['m'],'sample',v['N'],'count bounds',v['min_count'],v['max_count'],'cut',v['cut'])
        print('uniform mix   min bond    H to sparse truth   H to uniform')
        for a in v['fits']:print('%11g %10d %19.9f %15.9f'%(a['uniform_mix'],a['min_bond'],a['H_to_sparse'],a['H_to_uniform']))
    Path('sparse.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
