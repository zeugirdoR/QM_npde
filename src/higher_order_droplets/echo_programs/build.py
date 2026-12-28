"""Build and cross-check a real, third-order commutator circuit on two folds."""
from pathlib import Path
import hashlib, json, math, sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from verify import P0, THETA, settings, mean, summarize, close
ROOT = HERE.parent if (HERE.parent/'il_gates.py').exists() else HERE.parent.parent/'il_joint'
sys.path.insert(0, str(ROOT))

import numpy as np
import il_gates as gt, op_gates as og, tp_gates as tp, recombine as rc
import op, interleaved as il, memory as hm, signed as sg, hm_graph
from roots import Grid


def example():
    rng = np.random.default_rng(5911)
    X = rng.random((384,3))
    X[:,1] = (X[:,0]+.23*rng.normal(size=len(X)))%1.
    return X


def echo_gates(m,t):
    # Lists are chronological. Use primitive gate inverses so signs and order
    # are both reversed, including the internal order of the shifted sweep.
    if m < 2 or not math.isfinite(2*t):
        raise ValueError('Need m >= 2 and a finite angle')
    if not t:
        return []
    P,S = gt._sweeps(m,t,t)
    inv = tp._inverse
    W = inv(S) + inv(P) + S + P
    return inv(P) + inv(W) + P + W


def compile_qasm(r,b,edges,beta,delta,gamma,eta,theta,t):
    D = len(r)
    m = tp._bits(D)
    lines = og.compile_qasm(r,b,edges,beta,delta,gamma,eta,theta).splitlines()
    tail = m*(D+1)  # m measurements plus a length-mD inverse Haar for m >= 2.
    lines[-tail:-tail] = og._lines(echo_gates(m,t))
    return '\n'.join(lines)+'\n'


def counts(D,E,t):
    out = og.counts(D,E)
    m = tp._bits(D)
    if t:
        out['ry']+=20*m
        out['cx']+=48*m
        out['cx_equiv']+=48*m
    return out


def direct(X,t,wrong=False):
    # Explicit address-pair rotations. No CNOT synthesis or list inversion.
    Y = X.copy()
    m = tp._bits(len(X))
    for label,d in [('P',-1),('P',-1),('S',-1),('P',1),('S',1),
                    ('P',1),('S',-1),('P',-1),('S',1),('P',1)]:
        for i in (range(m) if d==1 or wrong else reversed(range(m))):
            j=(i+1)%m
            if label=='P':
                gt._pair(Y,i,i,d*t)
            else:
                gt._pair(Y,j,i,d*t,j)
    return Y


def dense(m,t):
    # Matrix product from definitions. The matrix index is row-major A*D+B.
    # Retain aggregate generators too, for a separate small-angle check.
    D = 1<<m
    values = []
    for shifted in (False,True):
        U = np.eye(D*D)
        A = np.zeros_like(U)
        for i in range(m):
            j = (i+int(shifted))%m
            p = np.arange(D*D)
            lo = p[((p & (1 << (j+m)))==0) & ((p & (1<<i))!=0)]
            hi = lo ^ (1 << (j+m)) ^ (1 << i) ^ ((1<<j) if shifted else 0)
            A[lo,hi],A[hi,lo] = -1.,1.
            c,s = np.cos(t),np.sin(t)
            U[lo],U[hi] = c*U[lo]-s*U[hi],s*U[lo]+c*U[hi]
        values.append((U,A))
    (P,A),(S,B) = values
    W = P@S@P.T@S.T
    K = A@B-B@A
    return W@P@W.T@P.T, K@A-A@K


def asymptotics(m=3):
    h = .004
    E,G = dense(m,h)
    D = E.shape[0]
    ref = np.linalg.norm(G)
    rows=[]
    for t in (h,h/2,h/4):
        E,_ = dense(m,t)
        F,_ = dense(m,-t)
        d = np.linalg.norm(E-np.eye(D))/t**3
        slope=(E-F)/(2*t**3)
        rows.append(dict(t=t, norm_over_cubic=d,
                         relative_cubic_error=np.linalg.norm(slope-G)/ref))
    assert rows[-1]['relative_cubic_error'] < 2.e-5
    assert abs(rows[-1]['norm_over_cubic']/ref-1.) < 2.e-5
    return dict(generator_frobenius=ref,rows=rows)


def run(save=False):
    g = Grid(3,1)
    X = example()
    config = dict(seed=5911,rows=384,dimensions=3,bits_per_axis=1,
                  cell_index='floor(2*x0) + 2*floor(2*x1) + 4*floor(2*x2)',
                  half_counts=[g.counts(H).tolist() for H in np.array_split(X,2)],
                  p0=P0,parameter_order=['time','beta','delta','gamma','eta'],theta=THETA,
                  memory_edges=[list(e) for e in hm_graph.edges(3)],
                  measured='A',fold_weights=[.5,.5],folds=[],
                  small_angle_check=asymptotics())
    errors = {}
    def check(key,x,y):
        errors[key]=max(errors.get(key,0.),close(x,y))
    for i,unit in enumerate(sg.split(g,X)):
        args = (*rc.program(unit,P0),THETA)
        poly = op.poly(hm.history(unit,P0),'net',tuple(P0[1:]))
        unchanged = op.evaluate(poly,THETA).tolist()
        model = il.Joint(hm.history(unit,P0),theta=THETA,angles=P0[1:])
        F,Y = og._state(*args[:7],0,True)
        Y = sum(og._operators(8,THETA))@Y
        check('seed',Y.ravel(),model.x.ravel())
        programs = {}
        for group,t in settings().items():
            path = HERE/f'fold_{i}_{group}.qasm'
            fresh = compile_qasm(*args,t)
            if save:
                path.write_text(fresh,encoding='ascii')
            raw = path.read_bytes()
            stored = raw.decode('ascii')
            p,q = gt.marginals(stored)
            for bank,x,y in zip(('A','B'),(p,q),gt.marginals(fresh)):
                check('recompiled_'+bank,x,y)
            M = F.T @ direct(Y,t)
            ref = (M**2).sum(axis=1),(M**2).sum(axis=0)
            check('pair_A',p,ref[0])
            check('pair_B',q,ref[1])
            state = gt.replay_state(stored)
            check('pair_amplitudes',state[:64],M.T.ravel())
            U,G = dense(3,t)
            exact = F.T @ (U@model.x.ravel()).reshape(8,8)
            check('matrix_amplitudes',state[:64],exact.T.ravel())
            model_a,model_b = (exact*exact).sum(axis=1),(exact*exact).sum(axis=0)
            check('matrix_A',p,model_a)
            check('matrix_B',q,model_b)
            budget = counts(8,len(args[2]),t)
            if budget!=gt.inventory(stored):
                raise ValueError(f"Unexpected gate inventory in {path.name}")
            programs[group]=dict(file=path.name,sha256=hashlib.sha256(raw).hexdigest(),
                angle=t,gates=budget,A=p.tolist(),B=q.tolist(),
                reference_A=ref[0].tolist(),reference_B=ref[1].tolist(),
                model_A=model_a.tolist(),model_B=model_b.tolist(),
                wrong_inverse_l2=float(np.linalg.norm(M-F.T@direct(Y,t,True))))
            if t:
                assert programs[group]['wrong_inverse_l2']>1e-7
        laws = {bank:summarize({k:w[bank] for k,w in programs.items()}) for bank in ('A','B')}
        check('unmodified_fit',laws['A']['baseline'],unchanged)
        config['folds'].append(dict(fold=i,A_half=1-i,B_half=i,seed_edges=len(args[2]),
            programs=programs,laws=laws,unmodified_fit=unchanged))
    avg = {a:{k:mean([w['laws'][a][k] for w in config['folds']]) for k in laws[a]} for a in ('A','B')}
    config['averaged_laws']=avg
    config['TV'] = {bank:{k:float(.5*sum(abs(x-y) for x,y in zip(p,avg[bank]['baseline'])))
                            for k,p in table.items()} for bank,table in avg.items()}
    config['maximum_absolute_errors']=errors
    path = HERE/'manifest.json'
    if save:
        path.write_text(json.dumps(config,indent=2)+'\n')
    stored = json.loads(path.read_text())
    for a in ('A','B'):
        for k,p in avg[a].items():
            close(p,stored['averaged_laws'][a][k])
    print("Maximum absolute errors by check",json.dumps(errors,indent=2))
    print("TV from off",json.dumps(config['TV'],indent=2))
    for k in ('baseline','p12','p24'):
        print(k,config['folds'][0]['programs'][k]['gates'])
    print('Small angle check',config['small_angle_check'])


if __name__ == '__main__':
    run('--save' in sys.argv)
