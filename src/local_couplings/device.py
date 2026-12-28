"""Optional serial hardware interface. Local diagnostics never call a remote API."""
import json,time
from pathlib import Path
import numpy as np
from roots import Grid,validation_loss
import circuit,interpret,local,truth,summarize,fast_control
from benchmark import S
def checked(y,M,shots):
    a=np.asarray(y)
    if a.shape!=(M,) or a.dtype.kind not in ('i','u') or min(a)<0 or int(a.sum())!=shots:
        raise ValueError('Expected one nonnegative raw integer count per signal outcome with the full shot total.')
    return a

def fit_device(g,X,submit,shots=S):
    """submit receives QASM as a string and a shot count, returns all M integer counts."""
    ids=g.labels(X);n=3*len(ids)//4;v=np.bincount(ids[n:],minlength=g.M);loss=[]
    def query(seq):
        prog='\n'.join(circuit.export(g,seq))+'\n'
        return checked(submit(prog,shots),g.M,shots)
    for k,q,seq,trace in local.path(g,local.models(ids[:n],g.M)):
        y=query(seq);loss.append((validation_loss((y+.5)/(shots+.5*g.M),v),k))
    k=min(loss)[1];_,_,seq,_=local.solve(g,ids,k)
    return query(seq)/shots,k

def tape(g,X,seed):
    ids=g.labels(X);n=3*len(ids)//4;v=np.bincount(ids[n:],minlength=g.M);score=[]
    rng=np.random.default_rng(seed+53);records=[]
    for step,q,_,_ in local.path(g,local.models(ids[:n],g.M)):
        y=rng.multinomial(S,q/q.sum())
        score.append((validation_loss((y+.5)/(S+.5*g.M),v),step))
        records.append(y)
    k=min(score)[1];_,q,_,_=local.solve(g,ids,k)
    records.append(rng.multinomial(S,q/q.sum()))
    return records,k

def verify():
    seed=238004096;g=Grid(2,4);X=truth.data('curve',g,4096,seed)
    rng=np.random.default_rng(seed+53);log=[]
    def submit(qasm,shots):
        p,vec=interpret.simulate(qasm.splitlines())
        hist=rng.multinomial(shots,p/p.sum());log.append(hist)
        return hist
    p,k=fit_device(g,X,submit)
    ref,j=tape(g,X,seed)
    print('Gate replay, jobs and total shots',len(log),sum(map(sum,log)),'selected sweeps',k)
    print('Max discrepancy versus state-vector count tape at identical random seed',max(np.max(abs(x-y)) for x,y in zip(log,ref)))
    assert k==j and len(log)==8 and all(np.array_equal(x,y) for x,y in zip(log,ref))
    Path('raw_counts.json').write_text(json.dumps([h.tolist() for h in log]))
    try:checked(np.array([3,5]),2,10)
    except ValueError:pass
    else:raise AssertionError('Incomplete records accepted')

def time_host():
    out=[]
    for name,d,b in truth.CASES[:4]:
        g=Grid(d,b)
        for r in [x for x in summarize.read() if x['law']==name]:
            X=truth.data(name,g,r['N'],r['seed'])
            records,k=tape(g,X,r['seed']);it=iter(records)
            assert k==r['shotstop']
            start=time.perf_counter_ns()
            q,j=fit_device(g,X,lambda text,shots:next(it))
            host=(time.perf_counter_ns()-start)*1.e-6
            assert j==k and np.array_equal(q*S,records[-1])
            start=time.perf_counter_ns()
            f=fast_control.fit(g,X)
            cpu=(time.perf_counter_ns()-start)*1.e-6
            out.append(dict(seed=r['seed'],cpu=cpu,host=host,shots=8*S,width=g.m+1,cx=8*S*(12*(2*g.m-1)+6*(g.m-1))))
        print(name,len(out),flush=True)
    Path('host.json').write_text(json.dumps(out,indent=1))
    report(out)

def report(out):
    for k in ('cpu','host','shots','width','cx'):
        print('Median',k,np.median([x[k] for x in out]))
    print('Host faster than classical',sum(x['host']<x['cpu'] for x in out))
if __name__=='__main__':
    import sys
    verify()
    if '--timing' in sys.argv:time_host()
