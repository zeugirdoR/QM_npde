"""Independent archived-record and gate verification. No physical backend is required."""
from pathlib import Path
import numpy as np,json
import study,transfer,verify,experiment,truth
from roots import Grid
def read(name):
    return json.loads(Path(name+'.json').read_text())
def compare(x,y):
    if isinstance(x,dict):
        assert set(x)==set(y)
        for k in x:compare(x[k],y[k])
    elif isinstance(x,str):assert x==y
    else:assert np.allclose(x,y,rtol=1.e-10,atol=1.e-11)
def run():
    verify.test();verify.circuit_test(False);experiment.witnesses(False);experiment.small()
    print('all 45 gate tests passed',flush=True)
    x=read('signed');tr=read('transfer_signed')
    assert len(x)==len(tr)==224
    seeds=set()
    for r,t in zip(x,tr):
        assert r['seed']==t['seed'];seeds.add(r['seed'])
        compare(study.runone(r['case'],r['seed']),r)
        compare(transfer.one(r['case'],r['seed']),t)
    print('all 224 signed data sets re-evaluated',flush=True)
    x=read('grid');tr=read('transfer_grid')
    assert len(x)==len(tr)==240
    for law,dim,bits in truth.CASES:
        g=Grid(dim,bits);W=truth.continuous_weights(law,g)
        for r,t in zip(x,tr):
            if r['law']!=law:continue
            assert r['seed']==t['seed'];seeds.add(r['seed'])
            compare(study.allgrid(g,law,r['N'],r['seed'],W),r)
            compare(transfer.grid(g,W,r),t)
    assert len(seeds)==464
    print('all 240 multivariate data sets re-evaluated, 464 distinct data seeds',flush=True)
    experiment.demo(False)
    print('export and recorded-reply test passed',flush=True)
if __name__=='__main__':run()
