"""End-to-end CPU benchmark. No cost of a simulated query is interpreted as QPU time."""
from math import sqrt
import time,json,platform
from pathlib import Path
import numpy as np
import scipy
import fast_control,challenger,baselines,driver,transient as tr,circuit,truth
from roots import Grid
S=65536
ROUNDS=3
NAMES=['shortcut','ordered','sampled','host','direct','fast','walsh','gaussian','hist']
def one(law,g,X,seed,weights,loops=ROUNDS):
    # Build a deterministic raw record for checking reruns and zero-device-latency replay.
    oracle=driver.Ideal(np.random.default_rng(seed+7))
    y,log=driver.run(g,X,oracle,S)
    def run(method):
        if method=='ordered':return tr.fit_evolve(g,X)
        if method=='shortcut':return tr.fit(g,X)
        if method=='fast':return fast_control.fit(g,X)
        if method=='direct':return challenger.fit(g,X)
        if method=='sampled':return driver.run(g,X,driver.Ideal(np.random.default_rng(seed+7)),S)[0]
        if method=='host':return driver.run(g,X,driver.Replay(oracle.tape),S)[0]
        return getattr(baselines,method)(g,X)
    clocks={m:[] for m in NAMES};tables={}
    rng=np.random.default_rng(seed+11)
    for rep in range(loops):
        for k in rng.permutation(NAMES):
            start=time.perf_counter_ns();p=run(k);elapsed=(time.perf_counter_ns()-start)*1.e-6
            clocks[k].append(elapsed)
            if rep==0:tables[k]=p
            else:assert np.max(abs(p-tables[k]))<1.e-12
    assert np.array_equal(y,tables['sampled']) and np.array_equal(y,tables['host'])
    p,key=tr.fit(g,X,True);n=g.counts(X)
    seq=tr.schedule(g,n,key)
    amp=tr.propagate(g,seq)
    diff=float(np.max(np.abs(tables['ordered']-tables['shortcut'])))
    assert diff<1.e-10
    tables['sampled_ideal']=oracle.amplitudes**2
    tables['reversed']=tr.propagate(g,seq,'reverse')**2
    tables['simultaneous']=tr.propagate(g,seq,'simultaneous')**2
    # One shot batch at the noiselessly selected endpoint, for isolating final readout.
    tables['read_only']=np.random.default_rng(seed+13).multinomial(S,p/p.sum())/S
    tables['terminal']=(n+tr.ALPHA)/(len(X)+tr.ALPHA*g.M)
    # Hold basis fixed at its adaptive choice, switch the stopping band to the same one for everyone.
    b=key[0] if key[0]!='uniform' else 'fourier'
    tables['fixed']=tr.direct_amp(tr.spectrum(g,n,b),.95)**2
    # Reversing or collapsing the order is also allowed its own validation and refit.
    a,v,n=g.split(X)
    for alt in ('reverse','simultaneous'):
        altkey=('uniform',100.);best=tr.validation_loss(np.full(g.M,1/g.M),v)
        for basis in tr.BASES:
            s=tr.spectrum(g,a,basis)
            for stop in tr.STOPS+(0.,):
                vec=tr.propagate(g,tr.pulses(s,stop),alt)
                loss=tr.validation_loss(vec**2,v)
                if loss<best:best=loss;altkey=(basis,stop)
        tables[alt+'_tuned']=tr.propagate(g,tr.schedule(g,n,altkey),alt)**2
    scores={k:truth.assess(q,weights) for k,q in tables.items()}
    for k in NAMES:scores[k]['ms']=float(np.median(clocks[k]))
    resource=circuit.resources(g,log['pulse_executions'])
    resource['h']=(2*g.m+4)*log['pulse_executions']+g.m*log['shots']
    return dict(scores=scores,clocks=clocks,rule=key,pulses=len(seq),max_diff=diff,
        negative_mass=float(amp[amp<0]@amp[amp<0]),reverse_tv=float(.5*abs(p-tables['reversed']).sum()),
        sampled_info=log,resource=resource)
def run():
    print(platform.python_version(),np.__version__,scipy.__version__,platform.machine(),flush=True)
    rows=[]
    for j,(law,d,b) in enumerate(truth.CASES):
        g=Grid(d,b);Q=truth.continuous_weights(law,g)
        for N in truth.SIZES:
            one(law,g,truth.data(law,g,N,7302),7302,Q,1)
            for r in range(32 if j<4 else 16):
                seed=130000000+j*1000000+N+r*100
                X=truth.data(law,g,N,seed)
                result=one(law,g,X,seed,Q)
                rows.append(dict(law=law,d=d,bits=b,N=N,seed=seed,cohort='main' if j<4 else 'extra',**result))
            Path('trials.json').write_text(json.dumps(rows,indent=1))
            print(law,N,len(rows),flush=True)
if __name__=='__main__':run()
