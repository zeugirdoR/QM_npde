"""Verify seed and result alignment, calibrated settings, paired means and circuit counts."""
import numpy as np, study as sc, truth, cor_gate,chip,estimator as est
from roots import Grid
from pathlib import Path
from scipy.stats import t
from collections import Counter

def main():
    defs=[('calibration',('reuse','once','pure'),(1.,.5,.5)),('growcal',('reuse','pure'),(4.,8.))]
    ref=sc.read('test_sample.json');data=sc.read('holdout.json')
    def keys(rows):return [(r['case'],r['n'],r['seed']) for r in rows]
    assert len(set(keys(data)))==len(data)==576 and not set(keys(data)).intersection(keys(ref))
    for path,methods,params in defs:
        rows=sc.read(path+'.json')
        assert keys(rows)==keys(ref)
        for prefix,x in zip(methods,params):
            names=[k for k in rows[0]['res'] if k.startswith(prefix)]
            best=min(names,key=lambda k:sum(r['res'][k] for r in rows))
            assert float(best[len(prefix):])==x
    for fname in ('individual','interference'):
        rows=sc.read(fname+'.json');assert keys(rows)==keys(data)
        for d,r in zip(data,rows):
            q=r['res'];assert abs(q.get('h',q.get('reuse'))-d['res']['reuse'])<1.e-10
            if fname=='individual':assert q['support']>q['h'] and q['C']>q['A']
    x=np.array([r['res']['reuse']-r['res']['prior_tangent'] for r in data]).reshape(12,48)
    v=x.var(axis=1,ddof=1)/(48*12**2)
    spread=np.sqrt(v.sum())*t.ppf(.975,47*v.sum()**2/(v@v))
    np.testing.assert_allclose([x.mean(),x.mean()-spread,x.mean()+spread],sc.interval(data,'reuse','prior_tangent'),atol=1.e-12)
    print('Calibration, disjoint seeds, pairing, confidence interval and all shot certificates passed')
    times=sc.read('timing.json')
    assert keys(times)==keys(data[::48])
    for row in times:
        name,d,bits=next(a for a in truth.CASES if a[0]==row['case'])
        g=Grid(d,bits)
        f=est.learn(truth.data(name,g,row['n'],row['seed']),g.bits)
        P=f.plan;ops=cor_gate.ops(P.c,P.l,P.p,P.specs(1.))
        assert Counter(a[0] for a in ops)==row['inventory']
        assert row['total']==len(ops)*row['shots'] and row['wires']==3*g.m
    print('All twelve timed gate inventories match')
    g=Grid(2,2);f=est.learn(truth.data('curve',g,256,71403),2)
    for explicit,path in [(True,'correlation_fit.qasm'),(False,'correlation_compact.qasm')]:
        assert f.qasm(explicit)==Path(path).read_text()
    print('Both example circuits regenerate from the observed data')
if __name__=='__main__':main()
