"""MPS on longer chains. No state vector for m>8. Used from ip_rank.py."""
import math
import numpy as np
def overlap(left,right):
    x=np.ones((1,1))
    for l,r in zip(left.tensors,right.tensors,strict=True):
        x=sum(l[:,b,:].conj().T@x@r[:,b,:] for b in (0,1))
    return min(1.,abs(complex(x[0,0])))
def bound(mps):
    return math.sqrt(2)*math.sin(min(math.pi/2,mps.angle)/2)
def configs():
    from roots import Grid
    import truth
    for m in [8,12,16,24,32]:
        for name,b in [('chain',m//4),('uniform',1)]:
            seed=78230512896+37*m
            if name=='uniform':ids=np.random.default_rng(seed).integers(1<<m,size=8)
            else:ids=Grid(4,b).labels(truth.data(name,Grid(4,b),8,seed))
            for x,xp in ids.reshape(-1,2):
                yield (name,m,b,seed,int(x),int(xp))
def check_pair(config):
    from ip_rank import MPS,label,schedule,dense,marginal,dist
    name,m,b,seed,x,xp=config
    z=label(x,xp,m,b);t=schedule(m,b,.18,1.,m);phi=math.pi/2
    states=[MPS(2*m,z,c).evolve(t,phi) for c in [16,32]]
    B=[bound(s) for s in states];c=overlap(*states)
    # The nonnegative state overlap is invariant under pure global phases.
    hmix=math.sqrt(max(0.,1.-c))
    assert hmix<=sum(B)+1e-6
    out=dict(name=name,m=m,b=b,seed=seed,x=x,xp=xp,H16_bound=B[0],H32_bound=B[1],H1632_bound=hmix)
    if m<=8:
        v=dense(z,t,phi);ref=marginal(v,m,b)
        for cap,s,h in zip([16,32],states,B):
            h_obs=dist(ref,marginal(s.dense(),m,b))
            assert h_obs<=h+1.e-12
            out['H%d'%cap]=h_obs
    return out
def show_bounds(rows):
    for m in sorted(set(r['m'] for r in rows)):
        for name in ['chain','uniform']:
            subset=[r for r in rows if r['m']==m and r['name']==name]
            print('Bound m%d %s n%d'%(m,name,len(subset)),
                 *['%s=%.6g/%.6g'%(k,np.median([r[k] for r in subset]),max(r[k] for r in subset))
                   for k in ('H16_bound','H32_bound','H1632_bound')],flush=True)
