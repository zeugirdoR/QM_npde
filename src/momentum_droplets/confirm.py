"""Two additional populations, unavailable to the training rule except as rows."""
from pathlib import Path
import json,numpy as np
import truth,report,bench,learner as ln,fast_control
from roots import Grid
def run():
    a=[]
    for j,(law,d,b) in enumerate(truth.CASES[4:]):
        g=Grid(d,b);W=truth.continuous_weights(law,g)
        for N in (4096,65536):
            for i in range(32):
                seed=1546000000+j*1000000+N+100*i
                x=truth.data(law,g,N,seed);n=g.counts(x)
                pilot,rule=fast_control.fit(g,x,True)
                out={'grid':truth.assess(pilot,W)}
                for name,k in [('primary',8),('adaptive',8),('early',3)]:
                    q,_=ln.fit(g,n,pilot=None if name=='primary' else pilot,iters=k)
                    out[name]=truth.assess(q,W)
                a.append(dict(seed=seed,law=law,N=N,stats=out,rule=str(rule)))
            print(law,N,*[np.mean(report.val(a[-32:],key)) for key in a[-1]['stats']],flush=True)
    for k in ('primary','adaptive','early'):
        print(k,report.val(a,k).mean(),report.interval(a,k,'grid'),int(sum(report.val(a,k)<report.val(a,'grid'))))
    print('grid',report.val(a,'grid').mean())
    Path('confirm.json').write_text(json.dumps(a,indent=1))
if __name__=='__main__':run()
