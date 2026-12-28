"""Full graph timings on independent rows. Same units and aggregation as net_time.py."""
import net_time as old
import json,sys,time
from pathlib import Path
import numpy as np
import mesh,mesh_gate,study,trials,network as nw,truth,evaluate_net as ev,turns,overlap as o,model
keys=('mesh','first','second','deph','star','quad','dual','host')
def job(r,g):
    X,W=trials.sample(r['case'],g,r['n'],r['seed']);rng=np.random.default_rng(r['seed']+58721)
    cfg=dict(ev.policy())
    cfg['net']=study.read('tune_mesh.json')['policy']
    cfg['deph']=study.read('dephase_check.json')['mesh']['policy'][:2]
    Q=rng.random((1024,g.d))
    N=nw.fit(X,g.bits);t=N.pulse(*cfg['net']);edges=mesh.schedule(t)
    fitted=mesh.simulate(N.X,edges,mesh.cutoff(N.X))[0]
    counts=rng.multinomial(4096*g.M,fitted);times={k:[] for k in keys}
    for j in range(8):
        for k in rng.permutation(keys):
            start=time.perf_counter_ns()
            src=turns.source(g,X)
            if k=='quad':
                C=o.Cuts(src[2],o.split(g.d,g.bits));q=o.positive(src[2]+.08**2*o.diag_phase2(C))
            elif k=='dual':q=turns.Features(g,src).build(1.).shrink(*cfg['dual'])
            else:
                N,_=nw.from_source(g,src)
                if k=='star':q=N.coherent(*ev.policy()['net'])
                elif k=='host':
                    params=old.bind(N.X);q=counts/counts.sum()
                elif k=='deph':q=mesh.dephased(N.X,mesh.schedule(N.pulse(*cfg[k])))
                else:
                    z=1 if k=='first' else 2 if k=='second' else mesh.cutoff(N.X)
                    q=mesh.simulate(N.X,mesh.schedule(N.pulse(*cfg['net'])),z)[0]
            vals=model.query(g,q,Q)
            ms=(time.perf_counter_ns()-start)*1.e-6
            if j:times[k].append(ms)
            elif k in r['res'] and k!='first':
                h=np.sqrt(max(0.,1-np.sqrt(q)@W.mean(0)))
                assert abs(h-r['res'][k])<1e-7, (k, r['case'], h, r['res'][k], cfg)
    return dict(case=r['case'],n=r['n'],seed=r['seed'],ms=times,inv=mesh_gate.counts(g.m,len(t),len(edges)),cut=mesh.cutoff(N.X))
def report(rows):
    for stress in (False,True):
        w=[r for r in rows if r['case'].startswith('sign')==stress]
        strata=sorted({(r['case'],r['n']) for r in w})
        print('STRESS' if stress else 'ORDINARY','ms')
        for k in keys:
            meds=[np.median([r['ms'][k] for r in w if (r['case'],r['n'])==s]) for s in strata]
            print(k,round(np.median(meds),5))
        print('width cx_equiv',sorted(set((r['inv']['width'],r['inv']['cx_equiv']) for r in w)))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('mesh_time.json'));sys.exit()
    data=study.read('mesh_results.json')
    for a,b in zip(data,study.read('tune_mesh.json')['rows'],strict=True):
        assert a['seed']==b['seed']
        a['res']['mesh']=b['res']['c'];a['res']['deph']=b['res']['deph']
    rows=[job(r,nw.Grid(d,b)) for name,d,b in trials.CASES for n in truth.SIZES for r in [row for row in data if row['case']==name and row['n']==n][:2]]
    report(rows)
    if '--save' in sys.argv:Path('mesh_time.json').write_text(json.dumps(rows))
