"""Refit with two 16-site, 16-layer feature registers and a bounded-bond classical approximation."""
from pathlib import Path
import json
import numpy as np
import report,phase,estimator,truth,bench
from roots import Grid
def run():
    z=json.loads(Path('depth/overlap.json').read_text())[-1]
    assert z['width']==z['depth']==16
    G=np.clip(np.array(z['exact']),0.,1.);H=np.clip(np.array(z['metrics']['mps8']['approx']),0.,1.)
    orig=phase.credit
    def widecredit(kind):
        return .5+.5*(H if kind=='weak' else G)
    scores=[]
    try:
        phase.credit=widecredit
        for (law,n),grp in report.groups(report.read()):
            g=Grid(grp[0]['d'],grp[0]['bits']);pts=bench.cells(g);W=truth.continuous_weights(law,g)
            for r in grp:
                seed=r['seed'];X=truth.data(law,g,n,seed);pred={};stats={};rules={}
                for k,label in [('ideal','exact16'),('weak','mps8'),('shots','sample16')]:
                    f=estimator.fit(X,g.bits,k,4096,rng=seed+35);q=f.pdf(pts)/g.M
                    stats[label]=dict(**truth.assess(q,W),resources=f.resources)
                    pred[label]=q;rules[label]=f.rules
                for k in ['dephase','ideal','hist','grid']:stats[k]=r['stats'][k]
                dist=float(np.linalg.norm(np.sqrt(pred['exact16'])-np.sqrt(pred['mps8']))/np.sqrt(2))
                scores.append(dict(law=law,N=n,seed=seed,stats=stats,distance=dist,changed=rules['exact16']!=rules['mps8']))
    finally:phase.credit=orig
    Path('wide.json').write_text(json.dumps(scores,separators=(',',':')))
    summarize(scores)
def summarize(scores):
    print('Cases',len(scores))
    for k in ['exact16','mps8','sample16','dephase','ideal','hist','grid']:
        print(k,'mean H %.10f'%report.val(scores,k).mean(),'delta and CI vs exact16',report.interval(scores,k,'exact16'))
    print('max absolute split score deviation in population H',abs(report.val(scores,'exact16')-report.val(scores,'mps8')).max())
    print('median and max H between MPS and exact',np.median([r['distance'] for r in scores]),max(r['distance'] for r in scores))
    print('different rule selections',sum(r['changed'] for r in scores))
    print('median shot count',np.median([r['stats']['sample16']['resources']['shots'] for r in scores]))
if __name__=='__main__':run()
