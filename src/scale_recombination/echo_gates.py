"""Protected Droplet echo with literal and compiled OpenQASM 2 schedules.

compile(g, s, mode='AB', strength=1., literal=False, reflect=True) takes a real spatial
amplitude vector. Every joint word z=a+D*b is read by decode(g,z). All flags,
coins and work qubits are coherently returned to zero, with no conditioning.
"""
import numpy as np

import chip
import overlap as o
import router_gates as rg
from base import inverse, phase0, qft
from router_gates import decode, gatecounts


def _schedule(m, mode, strength):
    """Each prefix has a disjoint cube description of its reachable zero labels.

    A (mask, value) pair represents all labels x satisfying x & mask == value.
    For AB/BA only a constant number of labels have to be tested. For wide,
    each lower-bit prefix is a single cube. The final B adds two points.
    """
    if mode not in ('base','AB','BA','weak','wide'):
        raise ValueError('Unknown protected schedule')
    if not np.isfinite(strength):
        raise ValueError('Need a finite angle multiplier')
    if m < 2 and mode != 'base':
        raise ValueError('The nontrivial matchings require at least two address bits')
    D=1<<m
    full=D-1
    for j,(pulse,theta) in enumerate(o.sequence(mode,m)):
        if isinstance(pulse,int):
            # Wide has toggled bits 1 through pulse.
            cubes=[(full ^ ((1<<(pulse+1))-2),0)]
        elif mode=='wide':
            cubes=[(D//2,0)]
            if pulse=='B':
                cubes.extend([(full,D//2),(full,D-1)])
        elif mode=='BA':
            if j==0:
                cubes=[(full,0),(full,D-1)]
            else:
                cubes=[(full-1,0),(full-1,D-2)]
        else:
            cubes=[(full-1,0)]
            if pulse=='B':
                cubes.extend([(full,2),(full,D-1)])
        yield pulse,theta*strength,cubes


def _outside(w, cubes, flag, aux):
    # Start at one, then toggle once for the unique matching cube, if any.
    ops=[('x',flag)]
    for mask,value in cubes:
        controls=[q for i,q in enumerate(w) if mask>>i&1]
        flip=[('x',q) for i,q in enumerate(w) if (mask>>i&1) and not (value>>i&1)]
        ops+=flip+rg.mcx(controls,flag,aux)+inverse(flip)
    return ops


def scatter(U,V,plan,work,literal=False,tag_phase=0.):
    """Run either the original pulses with controlled inverse pulses or the reduced sequence."""
    if not plan:
        return []
    neq,coin,left,right,enable=range(work,work+5)
    aux=work+5
    diff=[('cx',u,v) for u,v in zip(U,V)]+[('x',v) for v in V]
    tag=[('x',neq)]+diff+rg.mcx(V,neq,aux)+inverse(diff)
    ops=tag.copy()
    if literal:
        for pulse,theta,_ in plan:
            mark=rg.conditional(U,V,coin,pulse,aux)
            ops+=mark+[('cu1',-theta,neq,coin)]+inverse(mark)
    if tag_phase:
        # Diagnostic only. Coherently phase paths with two nonzero frequencies.
        if not literal:raise ValueError('Use a literal forward pass for a phase tag')
        zeros=[((1<<len(U))-1,0)]
        check=_outside(U,zeros,left,aux)+_outside(V,zeros,right,aux)
        ops+=check+[('cu1',tag_phase,left,right)]+inverse(check)
    for pulse,theta,cubes in (reversed(plan) if literal else plan):
        test=_outside(U,cubes,left,aux)+_outside(V,cubes,right,aux)
        test+=rg.mcx([neq,left,right],enable,aux)
        if literal:
            test+=[('cx',neq,enable)]
        mark=rg.conditional(U,V,coin,pulse,aux)
        phase=theta if literal else -theta
        ops+=test+mark+[('cu1',phase,enable,coin)]+inverse(mark)+inverse(test)
    return ops+inverse(tag)


def compile(g,s,mode='AB',strength=1.,literal=False,reflect=True,tag_phase=0.):
    """Synthesize all loaders, protected scattering, reflections and measurements."""
    s=np.asarray(s)
    if s.size!=g.M or not np.isrealobj(s) or not np.all(np.isfinite(s)):
        raise ValueError('Expected one finite real amplitude per grid cell')
    s=s.astype(float).ravel()
    norm=np.linalg.norm(s)
    if norm==0 or not np.isfinite(norm):
        raise ValueError('Input must have a finite nonzero norm')
    s=s/norm
    U=list(range(g.m));V=list(range(g.m,2*g.m))
    task=list(_schedule(g.m,mode,strength))
    loaders=[rg.prepare(w,s) for w in (U,V)]
    trans=[sum((qft(w[i*g.bits:(i+1)*g.bits]) for i in range(g.d)),[]) for w in (U,V)]
    work=2*g.m
    if task:
        ops=loaders[0]+trans[0]+loaders[1]+trans[1]
        ops+=scatter(U,V,task,work,literal,tag_phase)
        # Each terminal reflection's final Fourier transform cancels the
        # change to the position basis which immediately follows.
        for w,F,L in zip((U,V),trans,loaders):
            ops+=inverse(F)
            if reflect:
                ops+=inverse(L)+phase0(w,np.pi,work)+L
    else:
        ops=loaders[0]+loaders[1]
    R=rg.prepare(V,rg.router_vector(s))
    ops+=inverse(R)+phase0(V,np.pi,work)+R
    return chip.export(ops,work)


def dense(g,s,mode='AB',strength=1.,literal=False,reflect=True):
    """Independent small reference. Reachable sets are enumerated here only."""
    s=np.array(s,dtype=float).ravel()
    s/=np.linalg.norm(s)
    shape=(g.B,)*g.d
    v=np.fft.ifftn(s.reshape(shape),norm='ortho').ravel()
    seq=o.sequence(mode,g.m)
    orders=[];occ=np.arange(g.M)==0;neq=~np.eye(g.M,dtype=bool)
    for pulse,theta in seq:
        p=o.perm(g.M,pulse)
        occ=occ|occ[p]
        protected=occ[:,None]|occ[None,:]
        orders.append((p,theta*strength,protected))
    state=np.outer(v,v)
    def apply(M,p,t,active):
        a,b=o.ab(t)
        return np.where(active,a*M+b*M[np.ix_(p,p)],M)
    if literal:
        for p,t,_ in orders:
            state=apply(state,p,t,neq)
        for p,t,P in reversed(orders):
            state=apply(state,p,-t,neq&P)
    else:
        for p,t,P in orders:
            state=apply(state,p,t,neq&~P)
    R=np.eye(g.M)-2*np.outer(v,v.conj())
    if reflect:
        state=R@state@R.T
    W=np.fft.fftn(state.reshape(shape+shape),norm='ortho').reshape(g.M,g.M)
    d=s.copy()
    d[0]+=1 if s[0]>=0 else -1
    return W@(np.eye(g.M)-2*np.outer(d,d)/np.dot(d,d))


def check():
    import device
    from roots import Grid
    rng=np.random.default_rng(451092)
    tested=0;maxerr=np.zeros(4);masktests=0
    for m in range(2,13):
        x=np.arange(1<<m)
        for mode in ('AB','BA','weak','wide'):
            reach=x==0
            for pulse,_,cubes in _schedule(m,mode,1.):
                p=o.perm(1<<m,pulse)
                reach=reach|reach[p]
                hits=sum((x & mask)==value for mask,value in cubes)
                assert np.array_equal(hits,reach) and np.array_equal(reach,reach[p])
                masktests+=1
    from itertools import product
    for g,reflect in product([Grid(3,1),Grid(2,2)],[True,False]):
        D=g.M
        coord=np.array(np.unravel_index(np.arange(D),(g.B,)*g.d)).T
        x=np.ravel_multi_index(np.moveaxis((coord[:,None,:]+coord[None,:,:])%g.B,2,0),(g.B,)*g.d)
        ids=decode(g,np.arange(D*D))
        assert np.array_equal(ids,x.T.ravel())
        for trial in range(2):
            s=rng.random(D) if trial==0 else rng.normal(size=D)
            s[0]=abs(s[0]) if trial==0 else -abs(s[0])
            s/=np.linalg.norm(s)
            for mode in ('base','AB','BA','weak','wide'):
                strength=1. if trial==0 else -.47
                A=dense(g,s,mode,strength,False,reflect)
                B=dense(g,s,mode,strength,True,reflect)
                target=np.bincount(x.ravel(),weights=abs(A.ravel())**2,minlength=D)
                for literal in [False,True]:
                    code=compile(g,s,mode,strength,literal,reflect)
                    p,psi=device.simulate(code)
                    assert len(p)==D*D and max(psi)<D*D
                    state=np.zeros(D*D,complex)
                    for i,z in psi.items():state[i]=z
                    exact=A.T.ravel()
                    phase=np.exp(1j*np.angle(np.vdot(exact,state)))
                    q=np.bincount(ids,weights=p,minlength=D)
                    err=[np.max(abs(A-B)),np.max(abs(p-abs(exact)**2)),
                         np.max(abs(q-target)),np.max(abs(state-phase*exact))]
                    assert max(err)<2.e-11
                    maxerr=np.maximum(maxerr,err);tested+=1
                    if trial==0 and mode in ('AB','wide'):
                        inv=gatecounts(code)
                        print('D',D,mode,'reflected' if reflect else 'unreflected','literal' if literal else 'compiled',
                              inv,'total gates',sum(inv['counts'].values()))
    print('prefix membership checks',masktests)
    print('gate replays',tested,'max error in echo equivalence / joint / folded / amplitude',maxerr)
    print('workspace returned to zero for every replay')
if __name__=='__main__':check()
