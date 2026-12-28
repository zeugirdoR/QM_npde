"""New independent data. Time binning, validation, fitting and 1024 density queries."""
from pathlib import Path
import numpy as np,time,platform,scipy,json
import truth,model,fast_control,classic,filter,pair
from roots import Grid
from dataclasses import dataclass
KEYS=('raw','exchange','both','tuned','shots','amplified','wiener','heat','grid','forest')
S=65536
@dataclass
class Table:
    g:Grid
    q:np.ndarray
    def pdf(self,X):return self.g.M*self.q[self.g.labels(X)]
def cells(g):
    return (((np.arange(g.M)[:,None]>>(np.arange(g.d)*g.bits))&(g.B-1))+.5)/g.B
def fit(k,g,X,seed):
    detail={}
    if k=='forest':return classic.fit(X,g.bits),detail
    if k=='grid':q=fast_control.fit(g,X)
    elif k=='heat':q,detail['t']=model.choose(g,X,'root')
    elif k=='tuned':q,detail=pair.tuned(g,X)
    elif k in ('amplified','wiener'):
        q,detail['R']=filter.selected(g,X,'fejer' if k=='amplified' else k)
    elif k=='raw':q=g.counts(X)/len(X)
    elif k in ('both','exchange','shots'):
        q,detail=pair.fit_n(g,g.counts(X),frac=float(k!='exchange'))
        if k=='shots':q=np.random.default_rng(seed+41).multinomial(S,q)/S
    else:raise KeyError(k)
    return Table(g,q),detail
def trial(law,g,n,seed,W,reps=3):
    X=truth.data(law,g,n,seed);rng=np.random.default_rng(seed+723)
    Q=rng.random((1024,g.d));times={k:[] for k in KEYS};out={};stats={}
    for it in range(reps):
        for k in rng.permutation(KEYS):
            a=time.perf_counter_ns();f,m=fit(k,g,X,seed);b=time.perf_counter_ns()
            z=f.pdf(Q);c=time.perf_counter_ns()
            times[k].append([(b-a)/1.e6,(c-b)/1.e6,(c-a)/1.e6])
            out[k]=f;stats[k]=m
    pts=cells(g);prob={}
    for k in KEYS:
        p=out[k].pdf(pts)/g.M;prob[k]=p
        ft,bt,mt=np.median(times[k],axis=0)
        stats[k].update(**truth.assess(p,W),fit_ms=ft,batch_ms=bt,ms=mt)
    p,q=prob['both'],prob['exchange']
    dist=np.linalg.norm(np.sqrt(p)-np.sqrt(q))/np.sqrt(2)
    assert dist**2<=stats['both']['scatter']/2+1.e-12
    return dict(seed=seed,law=law,N=n,d=g.d,bits=g.bits,M=g.M,stats=stats,clocks=times,dH=float(dist))
def run():
    print(platform.python_version(),np.__version__,scipy.__version__,'exact spatial reduction',flush=True)
    rows=[]
    for j,(law,d,b) in enumerate(truth.CASES[:4]):
        g=Grid(d,b);W=truth.continuous_weights(law,g)
        for n in truth.SIZES:
            trial(law,g,n,900753,W,1)
            for i in range(32):
                seed=984000000+j*1000000+n+100*i
                rows.append(trial(law,g,n,seed,W))
            Path('results.json').write_text(json.dumps(rows,separators=(',',':')))
            print(law,n,len(rows),flush=True)
if __name__=='__main__':run()
