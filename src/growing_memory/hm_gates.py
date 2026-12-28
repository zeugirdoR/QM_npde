"""OpenQASM 2 circuit with an unconditioned graph phase on intermediate B histories.

Run python3 hm_gates.py for ideal verification, or add --save to regenerate the
witness files. Requires NumPy, hm_graph, rc_gates, dy_gates and tp_gates.
"""
from operator import index
from pathlib import Path
import json
import math
import sys
import numpy as np
import hm_graph as graph
import rc_gates as rc
import dy_gates as dy
import tp_gates as tp
from tp_gates import inventory, replay, replay_state

HERE = Path(__file__).resolve().parent


def counts(D,E,mask=0,flip_a=False,flip_b=False,memory=True):
    """Exact unoptimized elementary counts including the seed loaders."""
    cost = rc.counts(D,E,mask,flip_a,flip_b)
    links = len(graph.edges(tp._bits(D))) if memory else 0
    cost['ry'] += 2*links
    cost['cx'] += links
    cost['cx_equiv'] += links
    return cost


def _history_cz(m):
    """Each B-B CZ acts on both A branches, including the zero address."""
    lines = []
    for early,late in graph.edges(m):
        i,j = m+early,m+late
        lines.extend((f'ry({math.pi/2:.17e}) q[{j}];',
                      f'cx q[{i}],q[{j}];',
                      f'ry({-math.pi/2:.17e}) q[{j}];'))
    return lines


def compile_qasm(r,b,edges,beta,delta,gamma,eta,mask=0,flip_a=False,flip_b=False,memory=True):
    """Insert graph phases between the signed emission and the history mask."""
    mask = index(mask)
    text = rc.compile_qasm(r,b,edges,beta,delta,gamma,eta,mask,flip_a,flip_b)
    if not memory:
        return text
    D = len(r)
    m = tp._bits(D)
    # Count lines back from the end of the existing compiled program.
    # Measurements, inverse A Haar, inverse flag, matched CZ, unsigned
    # inverse chain, then optional history-mask phases. Each multiplexer
    # with one or more controls emits equal numbers of Ry and CX gates.
    haar = m*(D//2)*(1+(m>1))
    tail = m + haar + 2*D + 3*m + 2*(4*m-2) + 4*mask.bit_count()
    lines = text.splitlines()
    lines[-tail:-tail] = _history_cz(m)
    return '\n'.join(lines)+'\n'


def write(path,*args,**kwargs):
    text = compile_qasm(*args,**kwargs)
    Path(path).write_text(text)
    return inventory(text)


def _phase(D,memory):
    """Independent integer parity of the interactions on each binary history."""
    if not memory:
        return np.ones(D)
    links = graph.edges(tp._bits(D))
    return np.array([(-1.)**sum(((y>>i)&1)*((y>>j)&1) for i,j in links) for y in range(D)])


def reference(r,b,edges,beta,delta,gamma,eta,mask=0,flip_a=False,flip_b=False,memory=True):
    """Dense direct path product, returned in A-cell by B-frame order."""
    F,W,_,_,Y,V = rc._parts(r,b,edges,beta,delta,gamma,eta,flip_a,flip_b)
    H = Y * (_phase(len(r),memory)*W[mask])
    Z = (H @ V)*W
    Z[0] = H[0]
    return F.T @ Z


def _exchange(r,b,edges,beta,delta,gamma,eta,mask,flip_a,flip_b,memory):
    """Explicit exchange-only formula, with the phase on the reference row too."""
    D = len(r)
    F = dy._dense_basis(r)
    C = F @ tp._reference(np.outer(r,b),r,edges) @ F.T
    assert np.max(abs(C[1:,1:])) < 1.e-12
    V = rc._chain(D,gamma,eta)
    xi = rc._chain(D,beta,delta)[:,0]
    W = rc._walsh(D)
    phase = graph.phase(tp._bits(D)) if memory else np.ones(D)
    Z = np.empty_like(C)
    Z[0] = C[0]*W[mask]*phase
    if flip_b:
        Z[0,1:] *= -1
    for k in range(1,D):
        w = -C[k,0] if flip_a else C[k,0]
        Z[k] = w*W[k]*(V.T @ (phase*W[k^mask]*xi))
    return F.T @ Z


def _test(r,b,edges,beta,delta,gamma,eta,mask=0,flip_a=False,flip_b=False,memory=True,text=None):
    args = r,b,edges,beta,delta,gamma,eta,mask,flip_a,flip_b,memory
    D = len(r)
    if text is None:
        text = compile_qasm(*args)
    assert inventory(text) == counts(D,len(edges),mask,flip_a,flip_b,memory)
    M = reference(*args)
    state = replay_state(text)
    p = replay(text)
    errs = [np.max(abs(state[:D*D]-M.T.ravel())),np.linalg.norm(state[D*D:]),
            np.max(abs(p-(M**2).sum(axis=1))),abs(p.sum()-1.)]
    if all(phi == 0. for _,_,phi in edges):
        errs.append(np.max(abs(state[:D*D]-_exchange(*args).T.ravel())))
    else:
        errs.append(0.)
    assert max(errs) < 5.e-12,errs
    return p,errs


def _means(args,flip_a=False,flip_b=False):
    """Exhaustive mask ensembles including all measurement outcomes."""
    D = len(args[0])
    return [np.mean([replay(compile_qasm(*args,z,flip_a,flip_b,on))
                     for z in range(D)],axis=0) for on in (True,False)]


def check():
    rng = np.random.default_rng(903165)
    records, deph, projected = [], [], []
    for D in (2,4,8,16,32,64):
        m = tp._bits(D)
        np.testing.assert_array_equal(_phase(D,True),graph.phase(m))
        for t in range(4):
            r,b = (rc._norm(rng.normal(size=D)) for _ in range(2))
            if t == 0:
                r = np.eye(D)[-1]
            edges = []
            for _ in range(t):
                u = rng.normal(size=D)
                edges.append((rc._norm(u-(u@r)*r),rng.uniform(-1.,1.),rng.uniform(-1.,1.) if t==3 else 0.))
            args = r,b,edges,*rng.uniform(-1.,1.,4)
            for fa,fb in ((False,False),(True,False),(False,True),(True,True)):
                mask = int(rng.integers(D))
                _,errs = _test(*args,mask,fa,fb)
                records.append(errs)
                assert compile_qasm(*args,mask,fa,fb,False) == rc.compile_qasm(*args,mask,fa,fb)
            if t in (2,3) and D <= 16:
                fa,fb = (t==2),(t==3)
                on,off = _means(args,fa,fb)
                deph.append(np.max(abs(on-off)))
                target = rc._history_projection(*args,fa,fb)
                projected.append(max(np.max(abs(on-target)),np.max(abs(off-target))))
    e = np.max(records,axis=0)
    assert max(max(deph),max(projected)) < 5.e-12
    return dict(random_programs=len(records),paired_history_ensembles=len(deph),
                max_amplitude_error=float(e[0]),max_flag_leakage_norm=float(e[1]),
                max_A_probability_error=float(e[2]),max_normalization_error=float(e[3]),
                max_exchange_formula_error=float(e[4]),
                max_dephased_memory_difference=float(max(deph)),
                max_explicit_projection_error=float(max(projected)))


def witnesses(save=False):
    results = {}
    for name,c1,c2,angles in (
        ('four',[5,2,1,3],[2,6,1,1],(.94,.49,.77,-.41)),
        ('sixteen',[2,3,7,1,4,2,1,3,6,1,1,2,3,4,7,2],
                    [7,1,2,3,2,8,5,1,1,4,6,2,3,2,1,3],(.73,-.43,.66,.34))):
        r,b = rc._norm(np.sqrt(c1)),rc._norm(np.sqrt(c2))
        D = len(r)
        x = np.arange(D)
        axes = [(-1.)**x,np.where(x%4<2,1.,-1.)+.5*(-1.)**x]
        edges = [(rc._norm(u-(u@r)*r),theta,0.) for u,theta in zip(axes,(.78,.62))]
        args = r,b,edges,*angles
        laws, costs = {},{}
        for label,on in (('on',True),('off',False)):
            path = HERE/('hm_witness_'+name+'_'+label+'.qasm')
            if save:
                write(path,*args,memory=on)
            text = path.read_text()
            law,_ = _test(*args,memory=on,text=text)
            np.testing.assert_allclose(law,replay(compile_qasm(*args,memory=on)),atol=3.e-13,rtol=0.)
            laws[label],costs[label] = law,inventory(text)
        hist,off = _means(args)
        np.testing.assert_allclose(hist,off,atol=3.e-13,rtol=0.)
        np.testing.assert_allclose(hist,rc._history_projection(*args),atol=3.e-13,rtol=0.)
        diff = laws['on']-laws['off']
        j = int(np.argmax(abs(diff)))
        tv = float(.5*np.abs(diff).sum())
        assert tv > 1.e-5 and .5*abs(laws['on']-hist).sum() > 1.e-5
        results[name] = dict(counts_A=c1,counts_B=c2,r=r.tolist(),b=b.tolist(),
            edges=[[u.tolist(),theta,phi] for u,theta,phi in edges],
            beta=angles[0],delta=angles[1],gamma=angles[2],eta=angles[3],
            links=[list(e) for e in graph.edges(tp._bits(D))],gates=costs,
            probabilities= {k:v.tolist() for k,v in laws.items()},
            dephased_on=hist.tolist(),dephased_off=off.tolist(),
            largest_change_cell=j,change_in_cell=float(diff[j]),
            TV_on_off=tv,TV_on_dephased=float(.5*np.abs(laws['on']-hist).sum()))
    path = HERE/'hm_witness.json'
    if save:
        path.write_text(json.dumps(results,indent=2)+'\n')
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
    compare(results,json.loads(path.read_text()))
    return results


if __name__ == '__main__':
    save = '--save' in sys.argv
    reports = [json.dumps(check(),indent=2)]
    for name,w in witnesses(save).items():
        j = w['largest_change_cell']
        reports.append(f"{name}: {w['gates']}, TV on/off {w['TV_on_off']:.10f}, "
                       f"TV vs dephased {w['TV_on_dephased']:.10f}, "
                       f"cell {j} off {w['probabilities']['off'][j]:.10f} on {w['probabilities']['on'][j]:.10f}")
    report = '\n'.join(reports)+'\n'
    if save:
        (HERE/'hm_witness_checks.txt').write_text(report)
    print(report,end='')
