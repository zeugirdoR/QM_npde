"""Compare emitted gates to dense matrix exponentials on all three banks."""
from pathlib import Path
import numpy as np
from scipy.linalg import expm
from scipy.sparse.linalg import expm_multiply
from roots import Grid
from router_gates import gatecounts
from device import simulate
from tri_gates import build


def unit(s):
    return np.asarray(s,float)/np.linalg.norm(s)


def dense(g,s,pulses):
    """Output tensor has axes A,B,C, with A the least significant in a word."""
    I = np.eye(g.M)/g.M
    s = unit(s)
    x = np.kron(np.kron(s,s),s)
    for a,p,q,u,v,t in pulses:
        factors = [np.outer(u,u)-I,np.outer(v,v)-I]
        factors.insert(a,np.outer(p,q)-np.outer(q,p))
        K = t*np.kron(np.kron(*factors[:2]),factors[2])
        if g.M<=4:
            x = expm(K)@x
        else:
            x = expm_multiply(K,x)
    return x.reshape((g.M,)*3)


def trial(g,s,pulses,save=False):
    pg = build(g,s,pulses)
    text = pg.qasm()
    inventory = gatecounts(text)
    assert pg.wires==inventory['wires'] and inventory['counts']==pg.inventory()
    assert sum(inventory['counts'].values())==pg.count()
    prob,z = simulate(text)
    assert max(z)<g.M**3 and len(prob)==g.M**3
    state = np.zeros(g.M**3,complex)
    for x,amplitude in z.items():
        state[x] = amplitude
    target = dense(g,s,pulses).T.ravel()
    phase = np.exp(1j*np.angle(np.vdot(target,state)))
    out = prob.reshape((g.M,)*3).T
    marg = np.stack([out.sum(axis=tuple(j for j in range(3) if i!=j)) for i in range(3)])
    tref = (target**2).reshape((g.M,)*3).T
    ref = np.stack([tref.sum(axis=tuple(j for j in range(3) if i!=j)) for i in range(3)])
    err = np.array([np.max(abs(state-phase*target)),np.max(abs(prob-target**2)),np.max(abs(marg-ref))])
    assert max(err)<2.e-11, (g,err)
    if save:
        Path('tri_demo.qasm').write_text(text)
        print('Demonstration',g,'wires',pg.wires,'logical gates',pg.count(),pg.inventory())
        print('All three address marginals in A,B,C order')
        print(marg)
        print('Average',marg.mean(0))
        print('Purities',[float(np.sum((F@F.T)**2)) for F in
              (np.moveaxis(target.reshape((g.M,)*3).T,i,0).reshape(g.M,-1) for i in range(3))])
    return err


def main():
    rng = np.random.default_rng(9084353)
    errors = []
    g = Grid(2,1)
    s = unit([5,1,3,2])
    u = unit([2,1,4,3])
    v = unit([3,4,1,5])
    w = unit([1,2,1,5])
    p = unit(w-s*(w@s))
    example = [(0,p,s,u,v,.87),(1,p,s,v,s,-.69),(2,p,s,u,v,.71)]
    errors.append(trial(g,s,example,True))
    for g in [Grid(1,1),Grid(2,1),Grid(1,2),Grid(3,1)]:
        for k in range(2):
            s = unit(rng.uniform(.01,1,g.M)) if k==0 else unit(np.ones(g.M))
            p,q = np.linalg.qr(rng.normal(size=(g.M,2)))[0].T
            u,v = unit(rng.normal(size=g.M)),unit(rng.normal(size=g.M))
            one = (0,p,q,u,v,.79)
            two = (1,p,q,v,u,-.68)
            three = (2,q,p,u,s,.4)
            e = np.eye(g.M)
            sparse = (2,e[0],e[1],s,s,-.43)
            cases = [[],[one],[two],[three],[sparse],[one,one,two,three,one],[sparse,one,sparse]]
            if g.M==8:
                cases = [[two],[one,three,sparse]]
            for seq in cases:
                errors.append(trial(g,s,seq))
    print(len(errors),'serialized circuits checked, scratch returned to zero')
    print('Maximum errors in amplitude, joint probability, marginal',np.max(errors,axis=0))


if __name__=='__main__':main()
