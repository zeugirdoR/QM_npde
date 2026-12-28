from pathlib import Path
import json
from collections import Counter
import numpy as np
import model,verify,internal,affinity,bench,gates,report,truth,extra
from roots import Grid
from sparse import simulator
def run():
    verify.run(True);internal.check(False);affinity.run(False)
    a=json.loads(Path('demo/outcomes.json').read_text());g=Grid(a['d'],a['bits'])
    inv=extra.inventory(g,a['ids'],a['tau'])
    for key in ('fixed','exact'):
        count=Counter(x[0] for x in gates.compile_ops(g,a['ids'],a['tau'],key,2))
        assert all(count[k]==inv[key][k] for k in ('cx','ccx','cu1','ry'))
    print('Checked gate inventory. Independent sparse sampler tests',simulator.smallcheck())
    allz=report.read();ext=json.loads(Path('extra.json').read_text())
    assert len(ext)==len(allz)==256
    for r,s in zip(allz,ext):
        assert s['seed']==r['seed'] and abs(r['stats']['shots']['H']-s['stats']['s65536'])<1.e-11
        assert r['delta']<1.e-11 and r['j']==1
    for (law,n),group in report.groups(allz):
        r=group[0];g=Grid(r['d'],r['bits'])
        W=truth.continuous_weights(law,g)
        y=bench.trial(law,g,n,r['seed'],W,1)
        for k in bench.KEYS:assert abs(y['stats'][k]['H']-r['stats'][k]['H'])<1.e-9
    assert next(z for z in json.loads(Path('adapt.json').read_text()) if z['selected'])['t']==0.
    print('PASS. Replayed all demonstration programs, checked 256 saved trials and refit 72 models.')
if __name__=='__main__':run()
