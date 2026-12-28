"""Equal-shot comparisons and direct classical pooling on the original paired inputs."""
import json,time
from pathlib import Path
import numpy as np
import estimator,phase,bench,report,truth
from roots import Grid
METHODS={'angle':('angle',0),'pool':('pool',0),'product4096':('product_shots',4096),'dephase4096':('dephase_shots',4096),'coherent16384':('shots',16384),'coherent65536':('shots',65536)}
def run():
    out=[]
    for (law,n),grp in report.groups(report.read()):
        g=Grid(grp[0]['d'],grp[0]['bits']);pts=bench.cells(g);W=truth.continuous_weights(law,g)
        for i,r in enumerate(grp):
            seed=r['seed'];X=truth.data(law,g,n,seed);rng=np.random.default_rng(seed+51)
            queries=rng.random((1024,g.d));test={}
            for key in rng.permutation(list(METHODS)):
                kind,s=METHODS[key];times=[]
                for _ in range(3 if s==0 else 1):
                    t0=time.perf_counter_ns();m=estimator.fit(X,g.bits,kind,s or 1,rng=seed+35)
                    m.pdf(queries);times.append((time.perf_counter_ns()-t0)*1e-6)
                test[key]=dict(ms=float(np.median(times)),H=truth.assess(m.pdf(pts)/g.M,W)['H'],resources=m.resources)
            if not i:
                t0=time.perf_counter_ns();m=estimator.fit(X,g.bits,'tapes',4096,rng=seed+35)
                m.pdf(queries);ms=(time.perf_counter_ns()-t0)*1.e-6
                test['raw']=dict(ms=ms,H=truth.assess(m.pdf(pts)/g.M,W)['H'],resources=m.resources)
            out.append(dict(law=law,N=n,seed=seed,stats={**test,**{k:r['stats'][k] for k in ['hist','ideal','shots','grid','always']}}))
        print('ran',law,n,flush=True)
    Path('followup.json').write_text(json.dumps(out,indent=1))
    summary(out)
def summary(z):
    print('method, trials, mean H, median ms, paired H difference to hist with 95% interval')
    for k in [*METHODS,'raw']:
        w=[r for r in z if k in r['stats']]
        print(k,len(w),'%.9f'%report.val(w,k).mean(),'%.4f'%np.median(report.val(w,k,'ms')),report.interval(w,k,'hist') if k!='raw' else 'one per stratum')
    for k in ('shots','ideal','coherent65536'):
        for ref in ('angle','pool','product4096','dephase4096','always'):
            print(k,'vs',ref,*['%.9f'%v for v in report.interval(z,k,ref)])
if __name__=='__main__':run()
