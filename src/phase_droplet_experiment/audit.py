"""Load the saved study, replay circuits, re-evaluate the model and check classical simulations."""
import json
from pathlib import Path
import numpy as np
import phase,estimator,verify,retained,truth,report,bench,large
from roots import Grid
def read(name):return json.loads(Path(name+'.json').read_text())
def run():
    verify.check();verify.demo(True);retained.check(False)
    rows=report.read();follow=read('followup');wide=read('wide');largeRows=read('large')
    assert len(largeRows)==16 and len(rows)==len(follow)==len(wide)==256
    for r,s,t in zip(rows,follow,wide):
        assert s['seed']==r['seed']==t['seed']
        assert r['stats']['shots']['H']==s['stats']['shots']['H']
        for k in ['ideal','hist','dephase','grid']:assert r['stats'][k]['H']==t['stats'][k]['H']
        b=r['stats']['shots']['resources']
        assert b['shots']==4096*b['splits'] and b['draws']==32*b['shots']
    assert not any(x['changed'] for x in wide)
    assert max(x['distance'] for x in wide)<8.02e-6
    tables=read('depth/overlap')
    assert np.max(abs(np.array(tables[0]['exact'])-phase.kernel()))<1.e-12
    assert max(abs(np.diag(np.array(tables[-1]['exact']))-1))<1.e-10
    assert max(abs(np.array(tables[-1]['exact'])-np.array(tables[-1]['metrics']['mps8']['approx'])).ravel())<.06918
    for idx,((law,n),group) in enumerate(report.groups(rows)):
        r=group[0];s=follow[32*idx];t=wide[32*idx];seed=r['seed']
        g=Grid(r['d'],r['bits']);pts=bench.cells(g);W=truth.continuous_weights(law,g);X=truth.data(law,g,n,seed)
        def check(m,ref):
            p=m.pdf(pts)/g.M
            assert abs(truth.assess(p,W)['H']-ref['H'])<1.e-10
            if 'resources' in ref:assert m.resources==ref['resources']
        for k in bench.KEYS:check(bench.fit(k,g,X,seed),r['stats'][k])
        for k in ['angle','pool','product_shots','dephase_shots']:
            key=k.replace('_shots','4096');m=estimator.fit(X,g.bits,k,4096,rng=seed+35)
            check(m,s['stats'][key])
        orig=phase.credit
        try:
            for key,mat in [('exact16',tables[-1]['exact']),('mps8',tables[-1]['metrics']['mps8']['approx'])]:
                f=.5+.5*np.clip(np.array(mat),0,1)
                phase.credit=lambda kind:f
                check(estimator.fit(X,g.bits,'ideal'),t['stats'][key])
        finally:phase.credit=orig
    for r in (largeRows[0],largeRows[8]):
        X=large.sample(r['law'],4096,np.random.default_rng(r['seed']))
        m=estimator.fit(X,2,'shots',rng=r['seed']+26)
        assert abs(large.H(r['law'],m,r['seed']+700)[0]-r['stats']['shots']['H'])<1.e-10
    print('PASS. Replayed 1,216 gate programs. Checked 256 paired data sets, 112 independent refits and two 32D refits.')
if __name__=='__main__':run()
