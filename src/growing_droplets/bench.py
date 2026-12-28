"""Dimension-growing Droplet experiment. No QPU, postselection or density oracle."""
import numpy as np
import scipy,time,json,platform
from pathlib import Path
import truth,local,fast_control,challenger,tensor,transient
from roots import Grid,validation_loss
S=65536
METHODS=('deep','shallow','compact','tensor','spectral','transient')
def train(g,X,rounds=None,sampled=None,shots=S,submit=None):
    ids=g.labels(X);s=3*len(ids)//4;va=np.bincount(ids[s:],minlength=g.M)
    F=local.models(ids[:s],g.M)
    losses=[];log=[]
    def output(q,seq):
        if submit is not None:
            import circuit
            raw=np.asarray(submit('\n'.join(circuit.export(g,seq))+'\n',shots))
        elif sampled is not None:raw=sampled.multinomial(shots,q/q.sum())
        else:return q
        if raw.shape!=(g.M,) or raw.dtype.kind not in 'iu' or raw.min()<0 or int(raw.sum())!=shots:
            raise ValueError('Expected a full raw integer count vector summing to the number of shots.')
        log.append(raw)
        return raw
    for k,q,seq,trace in local.path(g,F,rounds=rounds):
        result=output(q,seq)
        if log:result=(result+.5)/(shots+.5*g.M)
        losses.append((validation_loss(result,va),k))
    k=min(losses)[1]
    _,q,seq,trace=local.solve(g,ids,k,rounds)
    result=output(q,seq)
    if log:result=result/shots
    return result,seq,k,trace,log,q
def one(g,X,seed,W,reps=3):
    order=np.random.default_rng(seed+71)
    tables={};times={k:[] for k in METHODS}
    for rep in range(reps):
        for k in order.permutation(METHODS):
            start=time.perf_counter_ns()
            if k=='deep':p,gates,stop,trace,_,_=train(g,X)
            elif k=='shallow':p,_,shstop,_,_,_=train(g,X,rounds=1)
            elif k=='compact':p=fast_control.fit(g,X)
            elif k=='tensor':p,rank=tensor.fit(g,X)
            elif k=='spectral':p=challenger.fit(g,X)
            elif k=='transient':p=transient.fit(g,X)
            times[k].append((time.perf_counter_ns()-start)/1.e6)
            if k in tables:assert max(abs(p-tables[k]))<1.e-9
            tables[k]=p
    start=time.perf_counter_ns()
    shot,_,sk,_,log,ideal=train(g,X,sampled=np.random.default_rng(seed+351))
    finite_ms=(time.perf_counter_ns()-start)*1.e-6
    assert len(log)==8 and all(sum(y)==S for y in log)
    tables['shots']=shot;tables['noisy_selection']=ideal
    q=tables['deep']
    tables['readout']=np.random.default_rng(seed+833).multinomial(S,q/q.sum())/S
    tables['empirical']=g.counts(X)/len(X)
    tables['unrestricted']=local.classical(g,X)
    scores={k:truth.assess(p,W) for k,p in tables.items()}
    for k,ts in times.items():scores[k]['ms']=float(np.median(ts))
    scores['shots']['ms']=float(finite_ms)
    assert max(np.diff(trace))<2.e-10
    psi=local.forward(g,gates)
    assert max(abs(q-local.root(psi)**2))<1.e-10
    M=g.M;l=g.m//2
    # Contiguous bipartition. Memory at the low end of the final state.
    v=np.linalg.svd(psi.reshape(-1,2<<l),compute_uv=False)**2
    x=np.linalg.svd(np.sqrt(q).reshape(-1,1<<l),compute_uv=False)**2
    def stats(s):
        s=s/s.sum()
        return dict(entropy=float(-s@np.log2(np.maximum(s,1.e-300))),
            numerical=int(sum(s>1.e-20)),r99=int(1+np.searchsorted(np.cumsum(s),.99)),
            r9999=int(1+np.searchsorted(np.cumsum(s),.9999)))
    return dict(scores=scores,stop=stop,shallow_stop=shstop,tensor_rank=rank,
                shot_stop=sk,shots=8*S,clocks=times,loss=trace,state_cut=stats(v),
                root_cut=stats(x),gates=len(gates)),np.stack([A for j,A in gates])
def run():
    print('Environment',platform.python_version(),np.__version__,scipy.__version__,local.NATIVE,flush=True)
    rows=[];models={}
    for j,(name,d,b) in enumerate(truth.CASES):
        g=Grid(d,b);W=truth.continuous_weights(name,g)
        for n in truth.SIZES:
            one(g,truth.data(name,g,n,5991),5991,W,1)
            for i in range(32 if j<4 else 16):
                seed=481000000+j*1000000+n+100*i
                r,G=one(g,truth.data(name,g,n,seed),seed,W)
                rows.append(dict(seed=seed,law=name,d=d,bits=b,N=n,cohort='main' if j<4 else 'stress',**r))
                models[str(seed)]=G
            Path('trials.json').write_text(json.dumps(rows,indent=1))
            np.savez('gates.npz',**models)
            print('Completed',name,d,n,len(rows),flush=True)
if __name__=='__main__':run()
