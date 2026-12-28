"""Regenerate or cross-check this exact 3D example with the parent study code."""
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import numpy as np
import hm_graph
import hm_gates as gt
import memory as hm
import recombine as rc
import signed as sg
from roots import Grid
from verify import P0, close, mean, summarize


def example():
    rng = np.random.default_rng(5911)
    X = rng.random((384,3))
    X[:,1] = (X[:,0]+.23*rng.normal(size=len(X)))%1.
    return X


def run(save=False):
    g = Grid(3,1)
    X = example()
    config = dict(seed=5911,rows=384,dimensions=3,bits_per_axis=1,
                  cell_index='floor(2*x0) + 2*floor(2*x1) + 4*floor(2*x2)',
                  half_counts=[g.counts(H).tolist() for H in np.array_split(X,2)],
                  p0=P0,parameter_order=['time','beta','delta','gamma','eta'],
                  memory_edges=[list(e) for e in hm_graph.edges(3)],
                  fold_weights=[.5,.5],folds=[])
    variants = {f'mask_{j}':dict(mask=j) for j in range(8)}
    variants.update(off=dict(memory=False),flip_A=dict(flip_a=True),flip_B=dict(flip_b=True))
    errors = {}
    def check(key,x,y):
        errors[key]=max(errors.get(key,0.),close(x,y))
    for i,unit in enumerate(sg.split(g,X)):
        args = rc.program(unit,P0)
        model = hm.history(unit,P0)
        compiled = hm.Compiled(model.m,*P0[1:]).laws(model,extra=True)
        baseline = rc.laws(*rc.make(unit,P0))
        expected = {k:compiled[k].tolist() for k in ('net','reference','return_only')}
        expected.update(off=baseline['net'][0].tolist(),deph=baseline['deph'][0].tolist())
        sampler = hm.Sampler(model,P0[1:])
        forced = [float(sampler.draw(force=k)[1]) for k in range(8)]
        programs = {}
        for group,options in variants.items():
            path = HERE/f'fold_{i}_{group}.qasm'
            fresh = gt.compile_qasm(*args,**options)
            if save:
                path.write_text(fresh,encoding='ascii')
            raw = path.read_bytes()
            stored = raw.decode('ascii')
            p = gt.replay(stored)
            check('recompiled',p,gt.replay(fresh))
            check('dense',p,(gt.reference(*args,**options)**2).sum(axis=1))
            budget = gt.counts(8,len(args[2]),**options)
            if budget != gt.inventory(stored):
                raise ValueError(f"Unexpected gate inventory in {path.name}")
            programs[group]=dict(file=path.name,sha256=hashlib.sha256(raw).hexdigest(),
                                 options=options,gates=budget,probabilities=p.tolist())
        laws = summarize({k:w['probabilities'] for k,w in programs.items()})
        for k,z in expected.items():
            check(k,z,laws[k])
        check('sampler',laws['net'],forced)
        config['folds'].append(dict(fold=i,A_half=1-i,B_half=i,seed_edges=len(args[2]),
            programs=programs,laws=laws,model_laws=expected,sampler_probabilities=forced))
    avg = {key:mean([row['laws'][key] for row in config['folds']]) for key in laws}
    config['averaged_laws']=avg
    for key,p in avg.items():
        _,fit = hm.fit(X,1,key,P0)
        check('fit_'+key,fit,p)
    config['TV_from_net']={key:float(.5*sum(abs(x-y) for x,y in zip(p,avg['net']))) for key,p in avg.items()}
    config['maximum_absolute_errors']=errors
    path = HERE/'manifest.json'
    if save:
        path.write_text(json.dumps(config,indent=2)+'\n')
    stored = json.loads(path.read_text())
    for k,p in avg.items():
        close(p,stored['averaged_laws'][k])
    print("Maximum absolute errors by check",json.dumps(errors,indent=2))
    print("TV from net",config['TV_from_net'])
    print("Mask-zero gates per fold",config['folds'][0]['programs']['mask_0']['gates'])


if __name__ == '__main__':
    run('--save' in sys.argv)
