"""Regenerate or verify the 3D example using the parent study code."""
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
from verify import P0, THETA, close, mean, settings, summarize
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
        model = il.Joint(hm.history(unit,P0),theta=THETA,angles=P0[1:])
        programs = {}
        for group,options in settings().items():
            path = HERE/f'fold_{i}_{group}.qasm'
            fresh = gt.compile_qasm(*args,**options)
            if save:
                path.write_text(fresh,encoding='ascii')
            raw = path.read_bytes()
            stored = raw.decode('ascii')
            p,q = gt.marginals(stored)
            for bank,x,y in zip(('A','B'),(p,q),gt.marginals(fresh)):
                check('recompiled_'+bank,x,y)
            M = gt.reference(*args,**options)
            true_a,true_b = (M**2).sum(axis=1),(M**2).sum(axis=0)
            check('dense_A',p,true_a)
            check('dense_B',q,true_b)
            check('dense_amplitudes',gt.replay_state(stored)[:64],M.T.ravel())
            model_a = model.out(**options)
            check('model_A',p,model_a)
            check('model_amplitudes',gt.replay_state(stored)[:64],model.scratch.T.ravel())
            model_a_raw,model_b = model.marginal()
            check('model_A_raw',p,model_a_raw)
            check('model_B',q,model_b)
            budget = gt.counts(8,len(args[2]),options['cycles'])
            if budget!=gt.inventory(stored):
                raise ValueError(f"Unexpected gate inventory in {path.name}")
            programs[group]=dict(file=path.name,sha256=hashlib.sha256(raw).hexdigest(),
                options=options,gates=budget,A=p.tolist(),B=q.tolist(),
                reference_A=true_a.tolist(),reference_B=true_b.tolist(),model_A=model_a.tolist(),model_B=model_b.tolist())
        laws = {bank:summarize({k:w[bank] for k,w in programs.items()}) for bank in ('A','B')}
        check('unmodified_fit',laws['A']['baseline'],unchanged)
        swap = gt.reference(*args,.12,.12,1,swap_order=True)
        swapped = dict(A=(swap**2).sum(axis=1).tolist(),B=(swap**2).sum(axis=0).tolist())
        config['folds'].append(dict(fold=i,A_half=1-i,B_half=i,seed_edges=len(args[2]),
            programs=programs,laws=laws,swapped_c1_pp=swapped,unmodified_fit=unchanged))
    avg = {a:{k:mean([w['laws'][a][k] for w in config['folds']]) for k in laws[a]} for a in ('A','B')}
    config['averaged_laws']=avg
    for c in (1,2):
        for key,kind in ((f'c{c}_pp','net'),(f'c{c}_twirl','even'),(f'c{c}_flip','flip')):
            check('fit_'+kind,il.fit(X,1,kind,cfg=(.12,.12,c),folds=2)[1],avg['A'][key])
    config['TV']={}
    for a in ('A','B'):
        pair = avg[a]
        swap = mean([w['swapped_c1_pp'][a] for w in config['folds']])
        config['TV'][a]=dict(c1_vs_baseline=tv(pair['c1_pp'],pair['baseline']),
                             c2_vs_baseline=tv(pair['c2_pp'],pair['baseline']),
                             c1_vs_twirl=tv(pair['c1_pp'],pair['c1_twirl']),
                             c2_vs_twirl=tv(pair['c2_pp'],pair['c2_twirl']),
                             c1_vs_swapped=tv(pair['c1_pp'],swap))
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
    for k in ('baseline','c1_pp','c2_pp'):
        print(k,config['folds'][0]['programs'][k]['gates'])


if __name__ == '__main__':
    run('--save' in sys.argv)
