from pathlib import Path
import json
import numpy as np
import bench,report,verify,repeat,stress,sampler,pair,truth
from roots import Grid
from math import pi
def run():
    verify.run()
    repeat.check()
    sampler.check()
    rows=report.read();a=json.loads(Path('stress.json').read_text());b=json.loads(Path('repeat.json').read_text())
    assert len(rows)==len(a)==len(b)==256
    for x,y,z in zip(rows,a,b):
        assert x['seed']==y['seed']==z['seed']
        assert abs(x['stats']['both']['H']-z['stats']['fit_1'])<1.e-10
        assert abs(x['stats']['both']['H']-y['stats']['base'])<1.e-10
        assert abs(x['stats']['shots']['H']-y['stats']['L65536'])<1.e-10
        assert x['stats']['both']['dc_gain']>=-1.e-11
    for (law,N),sub in report.groups(rows):
        x=sub[0];g=Grid(x['d'],x['bits']);W=truth.continuous_weights(law,g)
        check=bench.trial(law,g,N,x['seed'],W,1)
        for k in bench.KEYS:assert abs(check['stats'][k]['H']-x['stats'][k]['H'])<1.e-10
        n=g.counts(truth.data(law,g,N,x['seed']))
        v,l,mask=pair.spectral(g,n);i=next(j for j,r in enumerate(rows) if r['seed']==x['seed'])
        angle=x['stats']['both']['beta']
        ops=stress.inventory(g,n,mask,pi/4,angle,check=True)
        assert ops==a[i]['ops']
        for name,T,ang in [('fit_9',9,angle),('strong_33',33,pi/4)]:
            q=repeat.simulate(g,n,mask,[('E',pi/4),('S',ang)]*T)
            assert abs(truth.assess(q,W)['H']-b[i]['stats'][name])<1.e-10
    print('PASS. 256 paired records, 80 independent refits, 16 multiround refits and eight compiler inventories.')
if __name__=='__main__':run()
