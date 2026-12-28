"""New seeds, paired repeated timings. Simulated shots and timings, no device."""
import json, time,platform,scipy
import numpy as np
from pathlib import Path
import memory as mm,fast_control,challenger,truth,transient,bath
from roots import Grid
S=mm.SHOTS
TIMED=('memory','sampled','fast','direct','prior','fresh','classical','quiet')
def trial(g,X,seed,weights,reps=3):
    clocks={key:[] for key in TIMED}
    order=np.random.default_rng(seed+17);tables={}
    for i in range(reps):
        for k in order.permutation(TIMED):
            start=time.perf_counter_ns()
            if k=='memory':q,rule=mm.fit(g,X,meta=True)
            elif k=='sampled':q,shot_rule,ideal,records=mm.acquire(g,X,np.random.default_rng(seed+51))
            elif k=='fast':q=fast_control.fit(g,X)
            elif k=='direct':q=challenger.fit(g,X)
            elif k=='prior':q=transient.fit(g,X)
            elif k=='fresh':q=bath.fit(g,X)
            else:q=mm.fit(g,X,k)
            clocks[k].append((time.perf_counter_ns()-start)*1.e-6)
            if k in tables:assert max(abs(q-tables[k]))<1.e-11
            tables[k]=q
    n=g.counts(X)
    tables['raw']=bath.pilot(n)**2
    tables['shotchoice']=ideal
    tables['readout']=np.random.default_rng(seed+71).multinomial(S,tables['memory']/tables['memory'].sum())/S
    for k in ('dephase','reset','quiet','fresh','classical'):
        if k not in tables:tables[k]=mm.fit(g,X,k)
        tables['fixed_'+k]=mm.refit(g,n,rule,k)
    scores={k:truth.assess(p,weights) for k,p in tables.items()}
    for k,v in clocks.items():scores[k]['ms']=float(np.median(v))
    tv={k:float(.5*np.sum(abs(q-tables['memory']))) for k,q in tables.items() if k.startswith('fixed_')}
    return dict(scores=scores,clocks=clocks,rule=rule,shot_rule=shot_rule,matched_tv=tv,
                jobs=len(records),shots=sum(int(r.sum()) for r in records))
def run():
    rows=[]
    print(platform.python_version(),np.__version__,scipy.__version__,flush=True)
    for j,(name,d,b) in enumerate(truth.CASES):
        g=Grid(d,b);weights=truth.continuous_weights(name,g)
        for n in truth.SIZES:
            trial(g,truth.data(name,g,n,5458),5458,weights,1)
            for i in range(32 if j<4 else 16):
                seed=219000000+1000000*j+n+i*100
                r=trial(g,truth.data(name,g,n,seed),seed,weights)
                rows.append(dict(law=name,d=d,bits=b,N=n,seed=seed,cohort='main' if j<4 else 'stress',**r))
            Path('trials.json').write_text(json.dumps(rows,indent=1))
            print(name,n,len(rows),flush=True)
if __name__=='__main__':run()
