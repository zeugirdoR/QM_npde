"""OpenQASM 2 address mixing before inverse Haar readout.

Run python3 op_gates.py for the ideal tests. Pass --save to regenerate examples.
Dependencies are NumPy and the adjacent hm_graph, hm_gates, rc_gates, dy_gates
and tp_gates modules.
"""
from operator import index
from pathlib import Path
import math
import json
import sys
import numpy as np
import hm_gates as hm
import rc_gates as rc
import dy_gates as dy
import tp_gates as tp
from tp_gates import replay, replay_state, inventory

HERE = Path(__file__).resolve().parent


def _mask(value,D):
    value = index(value)
    if not 0 <= value < D:
        raise ValueError("Address mask must fit in the A bank")
    return value


def counts(D,E,addr_mask=0,mask=0,memory=True):
    """Literal counts, retaining zero angles for the matched controls."""
    m = tp._bits(D)
    cost = hm.counts(D,E,mask=mask,memory=memory)
    extra = 2*_mask(addr_mask,D).bit_count() + ((2*m-1)*(D//2) if m > 1 else 0)
    for name in ('ry','cx','cx_equiv'):
        cost[name] += extra
    return cost


def _readout(D,theta,addr_mask):
    m = tp._bits(D)
    theta = float(theta)
    if not math.isfinite(2*theta):
        raise ValueError("Nonfinite address angle")
    addr_mask = _mask(addr_mask,D)
    gates = []
    for i in range(m):
        if addr_mask & (1<<i):
            # Conditional Ry(2 pi) is minus identity on the clean workspace.
            gates.extend(tp._mux(2*m,[i],[0.,2*math.pi]))
    if m == 1:
        return gates
    ctrl_L = []
    for i in range(1,m):
        controls = [j for j in range(m) if j!=i]
        angles = np.zeros(D//2)
        # Control bit 0 is b. Odd control addresses >= 3 select b=1 and
        # at least one other nonzero p bit, thus skipping the p=0 pair.
        angles[3::2] = math.pi/2
        ctrl_L.extend(tp._mux(i,controls,angles))
    central = np.full(D//2,2*theta)
    central[0] = 0.
    return gates + tp._inverse(ctrl_L) + tp._mux(0,range(1,m),central) + ctrl_L


def _lines(gates):
    return [f'cx q[{a}],q[{k}];' if op=='cx' else f'ry({a:.17e}) q[{k}];'
            for op,a,k in gates]


def compile_qasm(r,b,edges,beta,delta,gamma,eta,theta,addr_mask=0,mask=0,memory=True):
    """Add A phases and the real address rotation after flag uncomputation."""
    D = len(r)
    m = tp._bits(D)
    src = hm.compile_qasm(r,b,edges,beta,delta,gamma,eta,mask=mask,memory=memory)
    lines = src.splitlines()
    tail = m + m*(D//2)*(1+(m>1))
    lines[-tail:-tail] = _lines(_readout(D,theta,addr_mask))
    return '\n'.join(lines)+'\n'


def write(path,*args,**kwargs):
    text = compile_qasm(*args,**kwargs)
    Path(path).write_text(text)
    return inventory(text)


def _dense_L(D):
    """Independent sweep acting on rows of a real identity matrix."""
    m = tp._bits(D)
    L = np.eye(D//2)
    for i in range(m-1):
        for p in range(1,D//2):
            if (p>>i)&1:
                continue
            q = p+(1<<i)
            L[p],L[q] = (L[p]-L[q])/math.sqrt(2.),(L[p]+L[q])/math.sqrt(2.)
    return L


def _operators(D,theta):
    """Return the even and odd parts of U(theta) under theta -> -theta."""
    L = _dense_L(D)[1:,1:]
    even = math.cos(theta)*np.eye(D)
    even[0,0] = even[1,1] = 1.
    odd = np.zeros((D,D))
    odd[3::2,2::2] = math.sin(theta)*L
    odd[2::2,3::2] = -math.sin(theta)*L.T
    return even,odd


def _state(r,b,edges,beta,delta,gamma,eta,mask,memory):
    """Independent direct evolution to the input of the address readout."""
    F,W,_,_,Y,V = rc._parts(r,b,edges,beta,delta,gamma,eta,False,False)
    H = Y * (hm._phase(len(r),memory)*W[mask])
    X = (H @ V)*W
    X[0] = H[0]
    return F,X


def reference(r,b,edges,beta,delta,gamma,eta,theta,addr_mask=0,mask=0,memory=True):
    """Dense final amplitude matrix with A cells on rows and B bits on columns."""
    D = len(r)
    F,X = _state(r,b,edges,beta,delta,gamma,eta,mask,memory)
    a,c = _operators(D,theta)
    signs = rc._walsh(D)[_mask(addr_mask,D)]
    return F.T @ (a+c) @ (X*signs[:,None])


def laws(r,b,edges,beta,delta,gamma,eta,theta,mask=0,memory=True):
    """Control laws by orthogonal components and exact input-address projection."""
    F,X = _state(r,b,edges,beta,delta,gamma,eta,mask,memory)
    a,c = _operators(len(r),theta)
    Y,Z = F.T @ a @ X, F.T @ c @ X
    mean = (Y**2+Z**2).sum(axis=1)
    odd = 2*(Y*Z).sum(axis=1)
    return dict(net=mean+odd,minus=mean-odd,zero=((F.T@X)**2).sum(axis=1),
                twirl=mean,pinch=((F.T@(a+c))**2)@(X**2).sum(axis=1))


def _test(r,b,edges,beta,delta,gamma,eta,theta,addr_mask=0,mask=0,memory=True,text=None):
    D = len(r)
    args = r,b,edges,beta,delta,gamma,eta,theta,addr_mask,mask,memory
    if text is None:
        text = compile_qasm(*args)
    assert inventory(text) == counts(D,len(edges),addr_mask,mask,memory)
    M = reference(*args)
    state = replay_state(text)
    p = replay(text)
    err = [np.max(abs(state[:D*D]-M.T.ravel())),np.linalg.norm(state[D*D:]),
           np.max(abs(p-(M**2).sum(axis=1))),abs(p.sum()-1.)]
    assert max(err) < 5.e-12,err
    return p,err


def check():
    rng = np.random.default_rng(128410)
    records,columns,twirl,pinch,zero = [],[],[],[],[]
    for D in (2,4,8,16,32,64):
        m = tp._bits(D)
        for t in range(4):
            r,b = (rc._norm(rng.normal(size=D)) for _ in range(2))
            edges = []
            for _ in range(t):
                u = rng.normal(size=D)
                edges.append((rc._norm(u-(u@r)*r),rng.uniform(-1.,1.),rng.uniform(-1.,1.) if t==3 else 0.))
            args = r,b,edges,*rng.uniform(-1.,1.,4)
            theta = rng.uniform(-1.,1.)
            addr_mask = int(rng.integers(D))
            mask = int(rng.integers(D)) if t!=2 else 0
            memory = t != 1
            for am in (0,addr_mask):
                _,errs = _test(*args,theta,am,mask,memory)
                records.append(errs)
                # All D input columns use an idle B label, with workspace clean.
                ops = _lines(_readout(D,theta,am))
                raw = tp._run(2*m+1,ops,np.eye(D).ravel())
                A = sum(_operators(D,theta))*rc._walsh(D)[am]
                columns.append(max(np.max(abs(raw[:D*D]-A.T.ravel())),np.linalg.norm(raw[D*D:])))
            if D<=16 and t in (2,3):
                expected = laws(*args,theta,mask,memory)
                plus = np.array([replay(compile_qasm(*args,theta,z,mask,memory)) for z in range(D)])
                minus = replay(compile_qasm(*args,-theta,0,mask,memory))
                base = replay(compile_qasm(*args,0.,0,mask,memory))
                twirl.append(np.max(abs((plus[0]+minus)/2-expected['twirl'])))
                pinch.append(np.max(abs(plus.mean(0)-expected['pinch'])))
                old = replay(hm.compile_qasm(*args,mask=mask,memory=memory))
                zero.append(max(np.max(abs(base-old)),np.max(abs(base-expected['zero']))))
    e = np.max(records,axis=0)
    assert max(max(columns),max(twirl),max(pinch),max(zero)) < 5.e-12
    return dict(random_programs=len(records),complete_address_ensembles=len(pinch),
                max_amplitude_error=float(e[0]),max_flag_leakage_norm=float(e[1]),
                max_A_probability_error=float(e[2]),max_normalization_error=float(e[3]),
                max_all_columns_error=float(max(columns)),max_twirl_error=float(max(twirl)),
                max_pinch_error=float(max(pinch)),max_zero_error=float(max(zero)))


def witnesses(save=False):
    results = {}
    for name,c1,c2,angles in (
        ('four',[5,2,1,3],[2,6,1,1],(.94,.49,.77,-.41)),
        ('eight',[2,3,7,1,4,2,1,3],[6,1,1,2,3,4,7,2],(.73,-.43,.66,.34))):
        r,b = rc._norm(np.sqrt(c1)),rc._norm(np.sqrt(c2))
        D = len(r)
        x = np.arange(D)
        axes = [(-1.)**x,np.where(x%4<2,1.,-1.)+.5*(-1.)**x]
        edges = [(rc._norm(u-(u@r)*r),theta,0.) for u,theta in zip(axes,(.78,.62))]
        args = r,b,edges,*angles
        theta = .35
        prob,cost = {},{}
        for key,t in (('net',theta),('minus',-theta),('zero',0.)):
            path = HERE/('op_witness_'+name+'_'+key+'.qasm')
            if save:
                write(path,*args,t)
            text = path.read_text()
            p,_ = _test(*args,t,text=text)
            np.testing.assert_allclose(p,replay(compile_qasm(*args,t)),atol=4.e-13,rtol=0.)
            prob[key],cost[key] = p,inventory(text)
        prob['twirl'] = (prob['net']+prob['minus'])/2
        prob['pinch'] = np.mean([replay(compile_qasm(*args,theta,z)) for z in range(D)],axis=0)
        for key,expected in laws(*args,theta).items():
            np.testing.assert_allclose(prob[key],expected,atol=4.e-13,rtol=0.)
        tv = {k:float(.5*abs(z-prob['net']).sum()) for k,z in prob.items() if k!='net'}
        assert min(tv.values())>1.e-6
        results[name] = dict(counts_A=c1,counts_B=c2,r=r.tolist(),b=b.tolist(),
            edges=[[u.tolist(),t,phi] for u,t,phi in edges],beta=angles[0],delta=angles[1],
            gamma=angles[2],eta=angles[3],theta=theta,gates=cost,
            probabilities={k:p.tolist() for k,p in prob.items()},TV_from_net=tv)
    path = HERE/'op_witness.json'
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
        reports.append(f"{name}: {w['gates']['net']}, TV relative to +theta {w['TV_from_net']}")
    report = '\n'.join(reports)+'\n'
    if save:
        (HERE/'op_witness_checks.txt').write_text(report)
    print(report,end='')
