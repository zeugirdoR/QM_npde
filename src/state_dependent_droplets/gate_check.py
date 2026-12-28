"""Independent dense projector reference versus compiled OpenQASM 2.

Both low and high address bits contribute to every reported probability.
"""
from pathlib import Path
import numpy as np
import device
from roots import Grid
from pair_gates import decode
from router_gates import gatecounts
from live_gates import build


def dense(g, s, b, eta=.125, rounds=2, frozen=False):
    s, b = np.asarray(s, float), np.asarray(b, float)
    s, b = s/np.linalg.norm(s), b/np.linalg.norm(b)
    start = np.outer(s, s).astype(complex)
    anchor = np.outer(b, s)
    state = start.copy()
    shifts = [(0, 0, 1.)] + [(i, sign, -1/(2*g.d))
                           for i in range(g.d) for sign in (-1, 1)]
    shape = (g.B,)*(2*g.d)
    for _ in range(rounds):
        ref = start if frozen else state.copy()
        for j, shift, weight in shifts:
            for sigma in (1, -1):
                # Evaluate the ideal rank-one phase update with no compiler identities.
                v = anchor + (1j*sigma - 1)*ref*np.vdot(ref, anchor)
                axes = (g.d-1-j, 2*g.d-1-j)
                v = np.roll(v.reshape(shape), (shift, shift), axis=axes).reshape(state.shape)
                state += np.expm1(1j*sigma*eta*weight/2)*np.vdot(v, state)*v
    d = s.copy()
    d[0] += 1
    state -= (2/(d@d))*np.outer(state@d, d)
    return state.T.ravel()


def trial(g, s, b, eta, rounds, frozen, name=None):
    pg = build(g, s, b, eta, rounds, frozen)
    text = pg.qasm()
    if name:
        Path(name+'.qasm').write_text(text)
    inv = gatecounts(text)
    assert inv['wires'] == pg.wires and inv['counts'] == pg.inventory()
    assert sum(inv['counts'].values()) == pg.count()
    p, vals = device.simulate(text)
    assert max(vals) < g.M**2
    ref = dense(g, s, b, eta, rounds, frozen)
    y = np.zeros_like(ref)
    for k, v in vals.items():
        y[k] = v
    def fold(x):
        return np.bincount(decode(g, np.arange(len(x))), weights=x, minlength=g.M)
    q = fold(p)
    err = np.array([max(abs(y-ref)), max(abs(p-abs(ref)**2)),
                    max(abs(q-fold(abs(ref)**2)))])
    assert max(err) < 2.e-10, (g, eta, rounds, frozen, err)
    assert abs(sum(q)-1) < 2.e-10
    if name:
        print(name, 'wires', pg.wires, 'logical gates', pg.count(), pg.inventory())
        print('probabilities', np.array2string(q, precision=13))
    return q, err


def main():
    g = Grid(2, 1)
    s, b = [7,2,5,1], [2,4,1,8]
    vals = []
    errs = []
    for frozen, name in [(False, 'live_density'), (True, 'live_frozen')]:
        q, e = trial(g, s, b, .125, 2, frozen, name)
        vals.append(q)
        errs.append(e)
    print('TV between updated and frozen controls', abs(vals[0]-vals[1]).sum()/2)
    print('H between updated and frozen controls',np.linalg.norm(np.sqrt(vals[0])-np.sqrt(vals[1]))/np.sqrt(2))
    rng = np.random.default_rng(1020271)
    for g in (Grid(1, 1), Grid(1, 2), Grid(2, 1), Grid(1, 3)):
        s, b = rng.random((2,g.M))
        for eta, rounds, frozen in [(0., 2, False), (-.6, 1, True), (.3,1,False),
                                     (.17,2,False), (.17,2,True)]:
            _, e = trial(g, s, b, eta, rounds, frozen)
            errs.append(e)
    for g in (Grid(2, 2), Grid(3, 1)):
        s = np.ones(g.M)
        b = np.eye(g.M)[-1]
        _, e = trial(g, s, b, .3, 1, False)
        errs.append(e)
    print(len(errs), 'serialized circuits checked, all scratch bits clean')
    print('Maximum errors in amplitude, joint probability and decoded probability', np.max(errs, axis=0))


if __name__ == '__main__':
    main()
