"""Reproducible paired test. No timings here represent a physical quantum computer."""
import numpy as np
import json,platform,scipy,time
from pathlib import Path
from math import sqrt
from roots import Grid
import bath,baselines,fast_control,challenger,transient,truth
S=65536
METHODS=['tag','sampled','fast','direct','gaussian','walsh','prior','raw']
def one(g,X,seed,weights,reps=3):
    tables={};times={k:[] for k in METHODS}
    order=np.random.default_rng(seed+11)
    for _ in range(reps):
        for k in order.permutation(METHODS):
            start=time.perf_counter_ns()
            if k=='tag':p,info=bath.fit(g,X,meta=True)
            elif k=='sampled':p,rule,L,ideal=bath.simulate(g,X,S,np.random.default_rng(seed+5))
            elif k=='fast':p=fast_control.fit(g,X)
            elif k=='direct':p=challenger.fit(g,X)
            elif k=='prior':p=transient.fit(g,X)
            elif k=='raw':p=bath.pilot(g.counts(X))**2
            else:p=getattr(baselines,k)(g,X)
            elapsed=(time.perf_counter_ns()-start)*1.e-6
            times[k].append(elapsed)
            if k in tables:assert np.max(abs(p-tables[k]))<2.e-12
            tables[k]=p
    tables['sampled_ideal']=ideal
    tables['readonly']=np.random.default_rng(seed+17).multinomial(S,tables['tag'])/S
    tables['blind']=bath.fit(g,X,mode='blind')
    tables['flag']=bath.fit(g,X,mode='flag')
    tables['same_flag']=bath.predict(g,g.counts(X),info['rule'],mode='flag')
    tables['r1']=bath.fit(g,X,r=1)
    scores={k:truth.assess(p,weights) for k,p in tables.items()}
    for k in METHODS:scores[k]['ms']=float(np.median(times[k]))
    assert len(L)==18 and sum(tables['sampled'])*S==S
    return dict(scores=scores,times=times,info=info,shot_rule=rule,shots=S*len(L),
        expected_pilot_copies=float(S*sum(L)),expected_final_pilots=float(S*L[-1]),
        jobs=len(L),avg_bath_final=float(L[-1]))
def run():
    print(platform.python_version(),np.__version__,scipy.__version__,platform.machine(),flush=True)
    rows=[]
    for j,(name,d,b) in enumerate(truth.CASES):
        grid=Grid(d,b)
        w=truth.continuous_weights(name,grid)
        for n in truth.SIZES:
            one(grid,truth.data(name,grid,n,5147),5147,w,1)
            for i in range(32 if j<4 else 16):
                seed=206000000+j*1000000+n+i*100
                X=truth.data(name,grid,n,seed)
                r=one(grid,X,seed,w)
                rows.append(dict(law=name,d=d,bits=b,N=n,seed=seed,cohort='main' if j<4 else 'stress',**r))
            print(name,n,'finished',len(rows),flush=True)
            Path('trials.json').write_text(json.dumps(rows,indent=1))
if __name__=='__main__':run()
