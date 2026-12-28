"""Controller timing treating a QPU as a zero-latency count source. No backend traffic."""
import time,json
from pathlib import Path
import numpy as np
import local,truth,fast_control,bench,analyze
from roots import Grid
def run():
    rows=analyze.read()
    out=[]
    for name,n,z in analyze.parts([r for r in rows if r['cohort']=='main']):
        # Every eighth trial in each stratum, selected by trial index only.
        for r in z[::8]:
            g=Grid(r['d'],r['bits']);seed=r['seed'];X=truth.data(name,g,n,seed)
            q,seq,k,_,counts,_=bench.train(g,X,sampled=np.random.default_rng(seed+351))
            assert k==r['shot_stop']
            it=iter(counts)
            start=time.perf_counter_ns()
            p,_,chosen,_,records,_=bench.train(g,X,submit=lambda code,S:next(it))
            ms=(time.perf_counter_ns()-start)*1.e-6
            assert np.array_equal(p,q) and chosen==k and len(records)==8
            start=time.perf_counter_ns();base=fast_control.fit(g,X)
            cpu=(time.perf_counter_ns()-start)*1.e-6
            out.append(dict(seed=seed,host=ms,compact=cpu,shots=r['shots'],width=g.m+1,cnot_per_shot=15*len(seq)-3))
        print('Complete',name,n,len(out),flush=True)
    Path('host.json').write_text(json.dumps(out,indent=1))
    report(out)
def report(out):
    print('Paired subset',len(out))
    for k in ('host','compact','width','shots','cnot_per_shot'):
        print('Median',k,np.median([x[k] for x in out]))
    print('Host faster',sum(x['host']<x['compact'] for x in out))
    print('Median CNOTs per fit',np.median([x['shots']*x['cnot_per_shot'] for x in out]))
if __name__=='__main__':run()
