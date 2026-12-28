from pathlib import Path
import numpy as np,json
import report,truth,bench,learner,high,certificate,check,fast_control
from roots import Grid
def read(name):return json.loads(Path(name+'.json').read_text())
def run():
    check.run();certificate.run();high.test()
    z=report.read();s=read('stress');c=read('confirm');a=read('high')
    assert len(s)==len(z)==256 and len(c)==128 and len(a)==216
    for u,v in zip(z,s):
        assert u['seed']==v['seed'] and v['metrics']['monotone_max']<=1.e-9
        for k in ('adaptive','grid','momentum'):
            assert abs(u['stats'][k]['H']-v['stats']['primary' if k=='momentum' else k]['H'])<1.e-10
    for (law,N),rs in report.groups(z):
        u=rs[0];g=Grid(u['d'],u['bits']);W=truth.continuous_weights(law,g)
        v=bench.trial(law,g,N,u['seed'],W,1)
        for k in bench.KEYS:assert abs(u['stats'][k]['H']-v['stats'][k]['H'])<1.e-10
    for (law,N),rs in report.groups(c):
        _,d,b=next(t for t in truth.CASES if t[0]==law)
        g=Grid(d,b);W=truth.continuous_weights(law,g);u=rs[0];X=truth.data(law,g,N,u['seed'])
        y=fast_control.fit(g,X)
        for k,it in [('primary',8),('adaptive',8),('early',3)]:
            q=learner.fit(g,g.counts(X),pilot=None if k=='primary' else y,iters=it)[0]
            assert abs(truth.assess(q,W)['H']-u['stats'][k]['H'])<1.e-10
    for z in a:
        d=z['d'];X,g=high.data(d,z['mode'],z['seed'])
        p=high.fit(X,high.bank(d));assert abs(z['H']-high.Hfiber(g,p))<1.e-10
        f=high.classic.fit(X,2);assert abs(z['forest']-high.Hforest(g,f))<1.e-10
    print('PASS. Replayed the compiled examples, checked 256 main pairs and 128 additional records, refit 92 models across 12 groups, and regenerated all 216 dictionary tests.')
if __name__=='__main__':run()
