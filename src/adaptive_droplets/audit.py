"""Audit QASM, raw-row streaming, seed replay and consistent outcome accounting."""
import math,json,sys
from pathlib import Path
import numpy as np
import check,adaptive as a,workflow,bench,followup,general
import truth
from roots import Grid
def onepass():
    class OnlyOnce:
        def __init__(self,x):self.a=x;self.calls=0
        def __iter__(self):
            self.calls+=1;assert self.calls==1
            yield from self.a
    rng=np.random.default_rng(32333)
    for d in (4,6,7,9):
        x=rng.integers(4,size=(221,d));it=OnlyOnce(x);n,A=workflow.summarize(it,d)
        assert it.calls==1
        z=a.signed_summary((x+.5)/4);p=workflow.Program(n,A,d)
        assert np.array_equal(z,p.dense())
    for x in [np.array([[0,0],[2,0]]),np.array([[0,0]])]:
        n,A=workflow.summarize(x,2);p=workflow.Program(n,A,2)
        assert p.discovery()==(None,0) and p.phase_jobs()==[]
        assert p.decode([]).pdf(np.zeros((1,2)))[0]==1
    j=json.loads(Path('demo/records.json').read_text())
    for v in j:
        if 'A' not in v:continue
        A={k:complex(*q) for k,q in enumerate(v['A']) if any(q)}
        m=workflow.Program(v['N'],A,int(v['D']).bit_length())
        d,T=m.discovery()
        assert T==v['T'] and d==Path('demo',v['name']+'_discover.qasm').read_text()
        jobs=m.phase_jobs(v['discovery'])
        for (ops,T),key in zip(jobs,['_real','_imag']):
            assert T==v['R'] and ops==Path('demo',v['name']+key+'.qasm').read_text()
        res=m.decode(v['phases'])
        assert np.allclose([[float(k),v.real,v.imag] for k,v in zip(res.ids,res.z)],v['model'])
    print('single-use iterator, inactive cases and all hardware-facing records passed')
def verify():
    onepass();check.test_prefix();check.gaussian();check.circuits(False)
    rows=json.loads(Path('sparse.json').read_text());assert len(rows)==320
    seed=set()
    for x in rows:
        seed.add(x['seed']);r=bench.trial(x['s'],x['seed'])
        assert np.allclose(x['values'],r['values'],atol=1e-11,rtol=0) and np.allclose(x['raw']['walsh'],r['raw']['walsh'])
    print('verified 320 primary sparse datasets',flush=True)
    rows=json.loads(Path('sensitivity.json').read_text());assert len(rows)==224
    for x in rows:
        seed.add(x['seed']);r=followup.run(x['s'],x['seed'])
        assert np.allclose(x['ret'],r['ret'],atol=1e-11,rtol=0) and np.allclose(x['alt'],r['alt'])
    print('verified 224 fresh threshold datasets',flush=True)
    rows=json.loads(Path('general.json').read_text());assert len(rows)==288
    for l,d,b in truth.CASES:
        g=Grid(d,b);W=truth.continuous_weights(l,g)
        for x in rows:
            if x['law']!=l:continue
            seed.add(x['seed']);r=general.trial(g,l,x['n'],x['seed'],W)
            assert np.allclose(x['raw'],r['raw'],rtol=0,atol=1e-10)
            assert abs(x['grid']-r['grid'])<1.e-10 and abs(x['matched']-r['matched'])<1.e-10
    assert len(seed)==832
    print('verified 288 continuous datasets and 832 unique seeds')
if __name__=='__main__':verify()
