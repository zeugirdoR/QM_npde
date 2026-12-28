"""Regenerate or verify the 3D example against the fitted exchange model."""
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
from verify import P0, THETA, close, mean, summarize
sys.path.insert(0,str(HERE.parent))
import numpy as np
import hm_graph
import op_gates as gt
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


def run(save=False):
    g = Grid(3,1)
    X = example()
    config = dict(seed=5911,rows=384,dimensions=3,bits_per_axis=1,
                  cell_index='floor(2*x0) + 2*floor(2*x1) + 4*floor(2*x2)',
                  half_counts=[g.counts(H).tolist() for H in np.array_split(X,2)],
                  p0=P0,parameter_order=['time','beta','delta','gamma','eta'],theta=THETA,
                  memory_edges=[list(e) for e in hm_graph.edges(3)],
                  fold_weights=[.5,.5],folds=[])
    variants = {f'addr_{j}':dict(theta=THETA,addr_mask=j) for j in range(8)}
    variants.update(minus=dict(theta=-THETA),zero=dict(theta=0.))
    errors = {}
    def check(key,x,y):
        errors[key]=max(errors.get(key,0.),close(x,y))
    for i,unit in enumerate(sg.split(g,X)):
        args = rc.program(unit,P0)
        expected = {k:v.tolist() for k,v in gt.laws(*args,THETA).items()}
        unchanged = hm.predict(unit,P0).tolist()
        model = hm.history(unit,P0)
        poly = op.poly(model,'net',tuple(P0[1:]))
        direct = dict(net=op.evaluate(poly,THETA),minus=op.evaluate(poly,-THETA),
                      zero=op.evaluate(poly,0.),twirl=op.evaluate(poly,THETA,True),
                      pinch=op.evaluate(op.poly(model,'pinch',tuple(P0[1:])),THETA))
        sampler = op.Sampler(model,THETA,P0[1:])
        # The unnormalized B columns sum to the unconditional law.
        sampler_law = np.sum([sampler.conditional(j) for j in range(8)],axis=0)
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
            budget = gt.counts(8,len(args[2]),addr_mask=options.get('addr_mask',0))
            if budget != gt.inventory(stored):
                raise ValueError(f"Unexpected gate inventory in {path.name}")
            programs[group]=dict(file=path.name,sha256=hashlib.sha256(raw).hexdigest(),
                                 options=options,gates=budget,probabilities=p.tolist())
        laws = summarize({k:w['probabilities'] for k,w in programs.items()})
        for k,z in expected.items():
            check(k,z,laws[k])
        check('unchanged_memory',laws['zero'],unchanged)
        for k,v in direct.items():
            check('model_'+k,laws[k],v)
        check('sampler',laws['net'],sampler_law)
        config['folds'].append(dict(fold=i,A_half=1-i,B_half=i,seed_edges=len(args[2]),
            programs=programs,laws=laws,dense_laws=expected,
            model_laws={k:z.tolist() for k,z in direct.items()},
            sampler_law=sampler_law.tolist(),unchanged_memory_law=unchanged))
    avg = {key:mean([row['laws'][key] for row in config['folds']]) for key in laws}
    config['averaged_laws']=avg
    for kind in ('net','twirl','pinch'):
        check('fit_'+kind,avg[kind],op.fit(X,1,kind,theta=THETA,folds=2)[1])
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
    print("Unmasked readout gates per fold",config['folds'][0]['programs']['addr_0']['gates'])


if __name__ == '__main__':
    run('--save' in sys.argv)
