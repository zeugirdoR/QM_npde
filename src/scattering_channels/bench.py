"""New independent data. Time binning, validation, fitting and 1024 density queries."""
from pathlib import Path
import numpy as np,time,platform,scipy,json
import truth,model,fast_control,classic,filter,pair
from roots import Grid
from dataclasses import dataclass
import channels
KEYS=('raw','base','full','tuned','reverse','dephased','shots','prior','amplified','wiener','grid','forest')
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
    elif k=='prior':q,detail=pair.fit_n(g,g.counts(X))
    elif k in ('amplified','wiener'):
        q,detail['R']=filter.selected(g,X,'fejer' if k=='amplified' else k)
    elif k=='raw':q=g.counts(X)/len(X)
    elif k in ('full','base','tuned','shots','dephased','reverse'):
        q,detail=channels.estimate(g,X,'full' if k=='shots' else k)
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
    def gap(k):return float(np.linalg.norm(np.sqrt(prob['full'])-np.sqrt(prob[k]))/np.sqrt(2))
    return dict(seed=seed,law=law,N=n,d=g.d,bits=g.bits,M=g.M,stats=stats,clocks=times,
        order_gap=gap('reverse'),dephase_gap=gap('dephased'),heat_gap=gap('base'))
def run():
    print(platform.python_version(),np.__version__,scipy.__version__,'exact convolution',flush=True)
    rows=[]
    for j,(law,d,b) in enumerate(truth.CASES[:4]):
        g=Grid(d,b);W=truth.continuous_weights(law,g)
        for n in truth.SIZES:
            trial(law,g,n,900754,W,1)
            for i in range(32):
                seed=1274000000+j*1000000+n+100*i
                rows.append(trial(law,g,n,seed,W))
            Path('results.json').write_text(json.dumps(rows,separators=(',',':')))
            print(law,n,len(rows),flush=True)
if __name__=='__main__':run()
