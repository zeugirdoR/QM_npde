"""Raw-index replay and independent resource sweeps. All training rows also appear in results.json."""
import time,json
from pathlib import Path
import numpy as np
import estimator,truth,bench,report
from roots import Grid

def run():
    out=[]
    for (law,n),group in report.groups(report.read()):
        g=Grid(group[0]['d'],group[0]['bits']);W=truth.continuous_weights(law,g)
        pts=bench.cells(g)
        for j,r in enumerate(group[:8]):
            seed=r['seed'];X=truth.data(law,g,n,seed)
            Q=np.random.default_rng(seed+51).random((1024,g.d))
            def test(kind,m=16,s=4096):
                tick=time.perf_counter_ns()
                model=estimator.fit(X,g.bits,kind,s,rng=seed+35,m=m)
                model.pdf(Q)
                elapsed=(time.perf_counter_ns()-tick)*1.e-6
                h=truth.assess(model.pdf(pts)/g.M,W)['H']
                return dict(H=h,ms=elapsed,resources=model.resources)
            res={'hist':r['stats']['hist'],'steady':r['stats']['steady']}
            for m in (4,8,32,64):res['m'+str(m)]=test('steady',m)
            for s in (256,1024,4096,16384,65536,262144):res['s'+str(s)]=test('shots',16,s)
            assert abs(res['s4096']['H']-r['stats']['shots']['H'])<1.e-12
            if j==0:
                res['raw']=test('tapes')
                print('raw replay',law,n,round(res['raw']['ms'],3),res['raw']['H'],res['raw']['resources'],flush=True)
            out.append(dict(law=law,n=n,seed=seed,results=res))
    Path('sensitivity.json').write_text(json.dumps(out,indent=1))
    print('configuration  trials  mean_H  mean_difference_from_counts  SE_diff  median_ms')
    for name in out[0]['results']:
        z=[r['results'] for r in out if name in r['results']]
        diff=np.array([r[name]['H']-r['hist']['H'] for r in z])
        print(name,len(z),'%.9f'%np.mean([r[name]['H'] for r in z]),'%.9f'%diff.mean(),'%.9f'%(diff.std(ddof=1)/np.sqrt(len(diff))),'%.4f'%np.median([r[name]['ms'] for r in z]))
if __name__=='__main__':run()
