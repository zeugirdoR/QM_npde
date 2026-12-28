"""Follow-up speed and accuracy check on disjoint seeds with the method frozen."""
from pathlib import Path
from time import perf_counter_ns
import json
import numpy as np
import transient as tr,fast_control,challenger,truth
from results import vec,interval
from roots import Grid

def trial(g,X,seed,w):
    fn=dict(ordered=tr.fit_evolve,shortcut=tr.fit,fast=fast_control.fit,direct=challenger.fit)
    rng=np.random.default_rng(seed+12)
    times={k:[] for k in fn};out={}
    for rep in range(3):
        for k in rng.permutation(list(fn)):
            t=perf_counter_ns();p=fn[k](g,X)
            times[k].append((perf_counter_ns()-t)*1.e-6)
            out[k]=p
    assert np.max(abs(out['ordered']-out['shortcut']))<1.e-11
    scores={k:dict(**truth.assess(p,w),ms=float(np.median(times[k]))) for k,p in out.items()}
    return dict(scores=scores,clocks=times)
def summary(rows):
    for k in ('ordered','shortcut','fast','direct'):
        print(k,'H, median CPU ms',vec(rows,k).mean(),np.median(vec(rows,k,'ms')))
    for k in ('fast','direct'):
        d=vec(rows,'ordered')-vec(rows,k);f=vec(rows,'ordered','ms')<vec(rows,k,'ms')
        print('Ordered minus',k,'mean and bounds',interval(rows,'ordered',k),'H wins, faster, both',sum(d<0),sum(f),sum((d<0)&f))
def run():
    rows=[]
    for j,(law,d,b) in enumerate(truth.CASES[:4]):
        g=Grid(d,b);w=truth.continuous_weights(law,g)
        for N in truth.SIZES:
            trial(g,truth.data(law,g,N,8602),8602,w)
            for rep in range(64):
                seed=160000000+j*1000000+N+rep*100
                X=truth.data(law,g,N,seed)
                rows.append(dict(law=law,N=N,seed=seed,**trial(g,X,seed,w)))
        print('Complete',len(rows),flush=True)
    Path('confirmation.json').write_text(json.dumps(rows,indent=1))
    summary(rows)
if __name__=='__main__':run()
