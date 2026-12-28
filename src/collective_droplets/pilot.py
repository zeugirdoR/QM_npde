import numpy as np,time
from roots import Grid
import collective as c
from tasks import draw,SUITE,quadrature
import challenger,baselines
for law,d,b in SUITE:
    g=Grid(d,b)
    q=quadrature(law,g,3,17).mean(0)
    for n in (4096,65536):
        for seed in (21001,21002):
            X=draw(law,g,n,np.random.default_rng(n+seed))
            start=time.perf_counter()
            a=c.fit_all(g,X);elapsed=time.perf_counter()-start
            def H(p):return round(float(np.sqrt(max(0,1-q@np.sqrt(p)))),5)
            print(law,n,seed,round(elapsed,3),{k:H(v*v) for k,(v,z) in a.items()},a['collective'][1], 'vs',H(challenger.fit(g,X)),H(baselines.walsh(g,X)),H(baselines.gaussian(g,X)),flush=True)
