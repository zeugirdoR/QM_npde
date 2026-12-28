"""Rebuild the 3D sign-parity fixture with the adjacent study modules."""
import hashlib
import json
import math
from pathlib import Path
import sys
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
from verify import P0, STRENGTH, THETA, close, mean, settings, summarize
sys.path.insert(0,str(HERE.parent))
import numpy as np
import hm_graph
import il_gates as gt
import interleaved as il
import op
import memory as hm
import recombine as rc
import signed as sg
from roots import Grid


def example():
    rng = np.random.default_rng(5911)
    X = rng.random((384,3))
    X[:,1] = (X[:,0]+.23*rng.normal(size=len(X)))%1.
    return X


def tv(x,y):
    return float(.5*sum(abs(a-b) for a,b in zip(x,y)))


def compile_qasm(args,angles):
    D = len(args[0])
    m = D.bit_length()-1
    if not angles:
        return gt.op.compile_qasm(*args)
    if len(angles)!=3 or m<2 or 2**m!=D:
        raise ValueError("Require three signed angles and at least two bits per bank")
    lines = gt.op.compile_qasm(*args).splitlines()
    plain,dressed = gt._sweeps(m,*angles[:2])
    end,_ = gt._sweeps(m,angles[2],0.)
    tail = m*(D+1)
    lines[-tail:-tail] = gt.op._lines(plain+dressed+end)
    return '\n'.join(lines)+'\n'


def direct(seed,F,angles):
    X = seed.copy()
    m = len(X).bit_length()-1
    for stage,t in enumerate(angles):
        for i in range(m):
            j = (i+1)%m
            if stage==1:
                gt._pair(X,j,i,t,j)
            else:
                gt._pair(X,i,i,t)
    return F.T@X


def paths(seed,F,angles):
    """Propagate eight transfer-parity amplitudes without sampling signed circuits."""
    D = len(seed)
    m = D.bit_length()-1
    x = np.zeros((8,D,D))
    x[0] = seed
    for stage,t in enumerate(angles):
        flip_stage = np.arange(8)^(1<<stage)
        c,s = math.cos(t),math.sin(t)
        for i in range(m):
            j = (i+1)%m if stage==1 else i
            for a in range(D):
                if a & (1<<j):
                    continue
                for b in range(D):
                    if not b & (1<<i):
                        continue
                    u,v = a^(1<<j),b^(1<<i)^((1<<j) if stage==1 else 0)
                    z,w = x[:,a,b].copy(),x[:,u,v].copy()
                    x[:,a,b] = c*z-s*w[flip_stage]
                    x[:,u,v] = c*w+s*z[flip_stage]
    y = F.T@x
    return {bank:dict(uniform=(y*y).sum((0,axis)).tolist(),
                      odd=(y*y[::-1]).sum((0,axis)).tolist())
            for bank,axis in [('A',2),('B',1)]}


def run(save=False):
    g = Grid(3,1)
    X = example()
    config = dict(seed=5911,rows=384,dimensions=3,bits_per_axis=1,
                  cell_index='floor(2*x0) + 2*floor(2*x1) + 4*floor(2*x2)',
                  half_counts=[g.counts(H).tolist() for H in np.array_split(X,2)],
                  p0=P0,parameter_order=['time','beta','delta','gamma','eta'],theta=THETA,
                  memory_edges=[list(e) for e in hm_graph.edges(3)],
                  measured='A',fold_weights=[.5,.5],folds=[])
    errors = {}
    def check(key,x,y):
        errors[key]=max(errors.get(key,0.),close(x,y))
    for i,unit in enumerate(sg.split(g,X)):
        args = (*rc.program(unit,P0),THETA)
        poly = op.poly(hm.history(unit,P0),'net',tuple(P0[1:]))
        unchanged = op.evaluate(poly,THETA).tolist()
        F,X0 = gt.op._state(*args[:-1],0,True)
        seed = sum(gt.op._operators(8,THETA))@X0
        model = il.Joint(hm.history(unit,P0),theta=THETA,angles=P0[1:])
        check('incoming',seed.ravel(),model.x.ravel())
        programs = {}
        for group,angles in settings().items():
            path = HERE/f'ho_{i}_{group}.qasm'
            fresh = compile_qasm(args,angles)
            if save:
                path.write_text(fresh,encoding='ascii')
            raw = path.read_bytes()
            stored = raw.decode('ascii')
            p,q = gt.marginals(stored)
            for bank,x,y in zip(('A','B'),(p,q),gt.marginals(fresh)):
                check('recompiled_'+bank,x,y)
            M = direct(seed,F,angles)
            true_a,true_b = (M**2).sum(axis=1),(M**2).sum(axis=0)
            check('dense_A',p,true_a)
            check('dense_B',q,true_b)
            check('dense_amplitudes',gt.replay_state(stored)[:64],M.T.ravel())
            Y = model.x.copy()
            for k,t in enumerate(angles):
                il.sweep(Y,t,second=k==1)
            Y = model.X.inverse(Y.T).T
            model_a,model_b = (Y**2).sum(axis=1),(Y**2).sum(axis=0)
            check('compiled_A',p,model_a)
            check('compiled_B',q,model_b)
            check('compiled_amplitudes',gt.replay_state(stored)[:64],Y.T.ravel())
            budget = gt.op.counts(8,len(args[2]))
            if angles:
                budget['ry']+=6*3
                budget['cx']+=14*3
                budget['cx_equiv']+=14*3
            if budget!=gt.inventory(stored):
                raise ValueError(f"Unexpected gate inventory in {path.name}")
            programs[group]=dict(file=path.name,sha256=hashlib.sha256(raw).hexdigest(),
                angles=angles,gates=budget,A=p.tolist(),B=q.tolist(),
                reference_A=true_a.tolist(),reference_B=true_b.tolist(),compiled_A=model_a.tolist(),compiled_B=model_b.tolist())
        laws = {bank:summarize({k:w[bank] for k,w in programs.items()}) for bank in ('A','B')}
        check('unmodified_fit',laws['A']['off'],unchanged)
        sectors = paths(seed,F,[STRENGTH]*3)
        for bank,v in sectors.items():
            for name,x in v.items():
                check('paths_'+bank+'_'+name,x,laws[bank][name])
        config['folds'].append(dict(fold=i,A_half=1-i,B_half=i,seed_edges=len(args[2]),
            programs=programs,laws=laws,path_expansion=sectors,unmodified_fit=unchanged))
    avg = {a:{k:mean([w['laws'][a][k] for w in config['folds']]) for k in laws[a]} for a in ('A','B')}
    config['averaged_laws']=avg
    config['TV']={}
    for a in ('A','B'):
        pair = avg[a]
        config['TV'][a] = {u+'_vs_'+v:tv(pair[u],pair[v]) for u,v in [
            ('positive','off'),('negative','off'),('positive','uniform'),('negative','uniform'),('positive','negative')]}
    config['maximum_absolute_errors']=errors
    path = HERE/'manifest.json'
    if save:
        path.write_text(json.dumps(config,indent=2)+'\n')
    stored = json.loads(path.read_text())
    for a in ('A','B'):
        for k,p in avg[a].items():
            close(p,stored['averaged_laws'][a][k])
    print("Maximum absolute errors by check",json.dumps(errors,indent=2))
    print("TV differences",json.dumps(config['TV'],indent=2))
    for k in ('off','ppp'):
        print(k,config['folds'][0]['programs'][k]['gates'])


if __name__ == '__main__':
    run('--save' in sys.argv)
