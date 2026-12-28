"""OpenQASM 2 compilation and independent two-bank tests for interleaved exchanges.

Use python3 il_gates.py to verify the saved witnesses. Add --save to refresh them.
The circuit measures only A. Both ideal marginals are available through marginals().
"""
from operator import index
from pathlib import Path
import json
import math
import sys
import numpy as np
import op_gates as op
import rc_gates as rc
import tp_gates as tp
from tp_gates import inventory, replay, replay_state

HERE = Path(__file__).resolve().parent


def _parameters(D,cycles):
    m = tp._bits(D)
    cycles = index(cycles)
    if m < 2 or cycles < 0:
        raise ValueError("Use D=2^m with m>=2 and a nonnegative integer cycle count")
    return m,cycles


def counts(D,E,cycles=1):
    """Exact unoptimized gate counts including the loaders and address mixer."""
    m,cycles = _parameters(D,cycles)
    cost = op.counts(D,E)
    cost['ry'] += 4*m*cycles
    cost['cx'] += 10*m*cycles
    cost['cx_equiv'] += 10*m*cycles
    return cost


def _exchange(a,b,t,spectator=None):
    # In the odd parity sector B becomes one and the angle acts on A.
    mark = [('cx',a,spectator)] if spectator is not None else []
    parity = [('cx',a,b)]
    return mark + parity + tp._mux(a,[b],[0.,2*t]) + parity + mark


def _sweeps(m,alpha,bridge):
    alpha,bridge = float(alpha),float(bridge)
    if not math.isfinite(2*alpha) or not math.isfinite(2*bridge):
        raise ValueError("Exchange angles must be finite")
    plain,dressed = [],[]
    for i in range(m):
        j = (i+1)%m
        plain.extend(_exchange(i,m+i,alpha))
        dressed.extend(_exchange(j,m+i,bridge,m+j))
    return plain,dressed


def compile_qasm(r,b,edges,beta,delta,gamma,eta,theta,alpha,bridge,cycles=1):
    """Compile the fixed address mixer once and then repeat only the sweeps."""
    D = len(r)
    m,cycles = _parameters(D,cycles)
    src = op.compile_qasm(r,b,edges,beta,delta,gamma,eta,theta)
    plain,dressed = _sweeps(m,alpha,bridge)
    if cycles == 0:
        return src
    lines = src.splitlines()
    tail = m + m*D  # m measurements and the final inverse sparse Haar on A.
    lines[-tail:-tail] = op._lines(plain+dressed)*cycles
    return '\n'.join(lines)+'\n'


def write(path,*args,**kwargs):
    text = compile_qasm(*args,**kwargs)
    Path(path).write_text(text)
    return inventory(text)


def marginals(text):
    """Return (A,B) from the ideal state. B is an unmeasured diagnostic."""
    n,m,_ = tp._program(text)
    P = replay_state(text).reshape(-1,1<<m,1<<m)**2
    return P.sum(axis=(0,1)),P.sum(axis=(0,2))


def replay_b(text):
    return marginals(text)[1]


def _pair(X,a,b,t,flip=None):
    """Rotate disjoint basis-address pairs directly. X has A rows and B columns."""
    idx = np.arange(len(X))
    row = idx[(idx & (1 << a))==0]
    col = idx[(idx & (1 << b))!=0]
    left = np.ix_(row,col)
    right = np.ix_(row ^ (1 << a), col ^ (1 << b) ^ (0 if flip is None else 1 << flip))
    x,y = X[left],X[right]
    c,s = math.cos(t),math.sin(t)
    X[left],X[right] = c*x-s*y,s*x+c*y


def _direct(X,alpha,bridge,cycles,swap_order=False,reverse_bridge=False):
    m,cycles = _parameters(len(X),cycles)
    X = X.copy()
    for _ in range(cycles):
        for dressed in ((True,False) if swap_order else (False,True)):
            idx = reversed(range(m)) if dressed and reverse_bridge else range(m)
            for i in idx:
                if dressed:
                    j = (i+1)%m
                    _pair(X,j,i,bridge,j)
                else:
                    _pair(X,i,i,alpha)
    return X


def reference(r,b,edges,beta,delta,gamma,eta,theta,alpha,bridge,cycles=1,
              *,swap_order=False,reverse_bridge=False):
    """Independent dense fit, direct pair rotations, inverse Haar on A only."""
    F,X = op._state(r,b,edges,beta,delta,gamma,eta,0,True)
    U = sum(op._operators(len(r),theta))
    return F.T @ _direct(U@X,alpha,bridge,cycles,swap_order,reverse_bridge)


def _test(*args,text=None):
    D = len(args[0])
    cycles = args[10] if len(args)>10 else 1
    if text is None:
        text = compile_qasm(*args)
    assert inventory(text) == counts(D,len(args[2]),cycles)
    M = reference(*args)
    state = replay_state(text)
    p,q = marginals(text)
    err = [np.max(abs(state[:D*D]-M.T.ravel())),np.linalg.norm(state[D*D:]),
           np.max(abs(p-(M**2).sum(axis=1))),np.max(abs(q-(M**2).sum(axis=0))),
           abs(p.sum()-1.),abs(q.sum()-1.)]
    assert max(err) < 5.e-12,err
    return p,q,err


def _truth_table():
    """Test sign and spectator action independently for every input basis state."""
    errors = []
    for t in (-math.pi/2,-.12,.12,math.pi/2):
        for dressed in (False,True):
            lines = op._lines(_exchange(0,1,t,2 if dressed else None))
            for x in range(8):
                target = np.zeros(8)
                a,b = x&1,(x>>1)&1
                if a==b:
                    target[x] = 1.
                else:
                    target[x] = math.cos(t)
                    target[x ^ (7 if dressed else 3)] = (1-2*a)*math.sin(t)
                y = tp._run(3,lines,np.eye(8)[x])
                errors.append(np.max(abs(y-target)))
    return max(errors)


def check():
    rng = np.random.default_rng(471181)
    records,orders,internal = [],[],[]
    for D in (4,8,16,32,64):
        m = tp._bits(D)
        for t in range(3):
            r,b = (rc._norm(rng.normal(size=D)) for _ in range(2))
            edges = []
            for _ in range(t):
                u = rng.normal(size=D)
                edges.append((rc._norm(u-(u@r)*r),rng.uniform(-1.,1.),rng.uniform(-1.,1.) if t==2 else 0.))
            args = r,b,edges,*rng.uniform(-1.,1.,5)
            alpha,bridge = rng.uniform(-1.,1.,2)
            for cycles in (0,1,2,3):
                text = compile_qasm(*args,alpha,bridge,cycles)
                _,_,err = _test(*args,alpha,bridge,cycles,text=text)
                records.append(err)
                if cycles==0:
                    assert text == op.compile_qasm(*args)
            # Use a dense normalized joint input independent of seed constraints.
            X = rc._norm(rng.normal(size=(D,D)))
            plain,dressed = _sweeps(m,alpha,bridge)
            for swap,ops in ((False,plain+dressed),(True,dressed+plain)):
                v = tp._run(2*m,op._lines(ops),X.T.ravel())
                target = _direct(X,alpha,bridge,1,swap_order=swap)
                assert np.max(abs(v-target.T.ravel())) < 2.e-13
            direct = _direct(X,alpha,bridge,1)
            orders.append(np.linalg.norm(direct-_direct(X,alpha,bridge,1,swap_order=True)))
            internal.append(np.linalg.norm(direct-_direct(X,alpha,bridge,1,reverse_bridge=True)))
    e = np.max(records,axis=0)
    truth = _truth_table()
    assert truth < 2.e-13 and min(orders)>1.e-8 and min(internal)>1.e-8
    return dict(random_programs=len(records),isolated_basis_tests=64,
                max_truth_table_error=float(truth),max_amplitude_error=float(e[0]),
                max_flag_leakage_norm=float(e[1]),max_A_probability_error=float(e[2]),
                max_B_probability_error=float(e[3]),max_normalization_error=float(max(e[4:])),
                min_state_difference_swapped_sweeps=float(min(orders)),
                min_state_difference_reversed_bridge_order=float(min(internal)))


def variants(t=.12):
    out = {'baseline':(0.,0.,0)}
    for c in (1,2):
        for x,s in (('p',1),('m',-1)):
            for y,u in (('p',1),('m',-1)):
                out[f'c{c}_{x}{y}'] = (s*t,u*t,c)
    return out


def witnesses(save=False):
    result = {}
    for name,c1,c2,angles in (
        ('four',[5,2,1,3],[2,6,1,1],(.94,.49,.77,-.41)),
        ('eight',[2,3,7,1,4,2,1,3],[6,1,1,2,3,4,7,2],(.73,-.43,.66,.34))):
        r,b = rc._norm(np.sqrt(c1)),rc._norm(np.sqrt(c2))
        D = len(r)
        x = np.arange(D)
        axes = [(-1.)**x,np.where(x%4<2,1.,-1.)+.5*(-1.)**x]
        edges = [(rc._norm(u-(u@r)*r),theta,0.) for u,theta in zip(axes,(.78,.62))]
        args = r,b,edges,*angles,.015
        A,B,cost = {},{},{}
        for key,(alpha,bridge,cycles) in variants().items():
            payload = (*args,alpha,bridge,cycles)
            text = compile_qasm(*payload)
            if key in ('baseline','c1_pp','c2_pp'):
                path = HERE/f'il_witness_{name}_{key}.qasm'
                if save:
                    path.write_text(text)
                text = path.read_text()
            A[key],B[key],_ = _test(*payload,text=text)
            cost[key] = inventory(text)
        for c in (1,2):
            for bank in (A,B):
                bank[f'c{c}_twirl'] = np.mean([bank[f'c{c}_{sign}'] for sign in ('pp','pm','mp','mm')],axis=0)
        M = reference(*args,.12,.12,1,swap_order=True)
        delta = lambda a,b: float(.5*np.abs(a-b).sum())
        tv = dict(A_baseline=delta(A['c1_pp'],A['baseline']),B_baseline=delta(B['c1_pp'],B['baseline']),
                  A_twirl=delta(A['c1_pp'],A['c1_twirl']),B_twirl=delta(B['c1_pp'],B['c1_twirl']),
                  A_swapped=delta(A['c1_pp'],(M*M).sum(axis=1)),B_swapped=delta(B['c1_pp'],(M*M).sum(axis=0)))
        assert min(tv.values())>1.e-7
        result[name] = dict(counts_A=c1,counts_B=c2,r=r.tolist(),b=b.tolist(),
            edges=[[u.tolist(),t,phi] for u,t,phi in edges],beta=angles[0],delta=angles[1],
            gamma=angles[2],eta=angles[3],theta=.015,alpha=.12,bridge=.12,gates=cost,
            A={k:p.tolist() for k,p in A.items()},B={k:p.tolist() for k,p in B.items()},TV_from_c1_pp=tv)
    path = HERE/'il_witness.json'
    if save:
        path.write_text(json.dumps(result,indent=2)+'\n')
    def compare(x,y):
        if isinstance(x,dict):
            assert x.keys()==y.keys()
            for key in x:
                compare(x[key],y[key])
        elif isinstance(x,list):
            assert len(x)==len(y)
            for a,b in zip(x,y):
                compare(a,b)
        else:
            assert abs(x-y)<1.e-11
    compare(result,json.loads(path.read_text()))
    return result


if __name__ == '__main__':
    save = '--save' in sys.argv
    reports = [json.dumps(check(),indent=2)]
    for name,w in witnesses(save).items():
        reports.append(f"{name}: {w['gates']['c1_pp']}, TV relative to one positive cycle {w['TV_from_c1_pp']}")
    report = '\n'.join(reports)+'\n'
    if save:
        (HERE/'il_witness_checks.txt').write_text(report)
    print(report,end='')
