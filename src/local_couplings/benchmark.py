"""Paired whole-pipeline CPU study. Nothing contacts an external device."""
from pathlib import Path
import time,platform,json
import numpy as np
import scipy
import local,truth,fast_control,challenger,transient
from roots import Grid,validation_loss
S=65536
METHODS=('joint','free','fast','spectral','transient')
def finite(g,X,seed):
    ids=g.labels(X);s=3*len(ids)//4;v=np.bincount(ids[s:],minlength=g.M)
    rng=np.random.default_rng(seed+53)
    qlist=[];records=[]
    for k,q,_,_ in local.path(g,local.models(ids[:s],g.M)):
        n=rng.multinomial(S,q/q.sum());records.append(n)
        qlist.append((validation_loss((n+.5)/(S+.5*g.M),v),k))
    _,k=min(qlist)
    _,q,seq,_=local.solve(g,ids,k)
    out=rng.multinomial(S,q/q.sum());records.append(out)
    assert len(records)==len(local.STOPS)+1 and all(x.sum()==S for x in records)
    return out/S,q,k,sum(int(x.sum()) for x in records)

def dephase(g,seq):
    # Removing path coherence at the turn equals averaging I and Z on memory.
    x=np.zeros((g.M,2));x[:,0]=1./np.sqrt(g.M)
    for i,(j,A) in enumerate(seq):
        x=local.unflat(A@local.flat(x,j),j)
        if i==g.m-1:x[:,1]*=-1
    return local.root(x)**2

def trial(g,X,seed,W,reps=3):
    res={};times={k:[] for k in METHODS}
    order=np.random.default_rng(seed+7)
    for rep in range(reps):
        for k in order.permutation(METHODS):
            start=time.perf_counter_ns()
            if k=='joint':p,seq,info=local.fit(g,X,meta=True)
            elif k=='free':p=local.classical(g,X)
            elif k=='fast':p=fast_control.fit(g,X)
            elif k=='spectral':p=challenger.fit(g,X)
            else:p=transient.fit(g,X)
            times[k].append((time.perf_counter_ns()-start)/1.e6)
            if k in res:assert np.max(abs(res[k]-p))<1e-10
            res[k]=p
    ids=g.labels(X)
    F=local.models(ids,g.M)
    p=res['joint']
    res['raw']=np.bincount(ids,minlength=g.M)/len(ids)
    res['dephase']=.5*(p+dephase(g,seq))
    res['product']=local.fit(g,X,'product')
    res['shots'],res['shotchoice'],chosen,shots=finite(g,X,seed)
    res['readout']=np.random.default_rng(seed+731).multinomial(S,p/p.sum())/S
    res['flat']=np.full(g.M,1/g.M)
    scores={k:truth.assess(y,W) for k,y in res.items()}
    for k,v in times.items():scores[k]['ms']=float(np.median(v))
    action={k:float(local.action(F,np.sqrt(res[k]))[0]) for k in ('joint','free','product','raw','fast','flat')}
    assert action['free']<=min(action.values())+1.e-10
    psi=local.forward(g,seq)
    assert np.max(abs(local.root(psi)**2-p))<1.e-10
    eig=np.linalg.eigvalsh(psi.T@psi)
    ent=float(-eig@np.log2(np.maximum(eig,1.e-20)))
    return dict(scores=scores,times=times,actions=action,shots=shots,shotstop=chosen,
                memory_TV=float(.5*sum(abs(p-res['dephase']))),entropy=ent,**info)
def run():
    rows=[]
    print('Python, NumPy, SciPy, native',platform.python_version(),np.__version__,scipy.__version__,local.NATIVE,flush=True)
    for j,(name,d,b) in enumerate(truth.CASES):
        g=Grid(d,b);W=truth.continuous_weights(name,g)
        for n in truth.SIZES:
            trial(g,truth.data(name,g,n,5588),5588,W,1)
            for i in range(32 if j<4 else 16):
                seed=238000000+1000000*j+n+100*i
                r=trial(g,truth.data(name,g,n,seed),seed,W)
                rows.append(dict(law=name,d=d,bits=b,N=n,seed=seed,cohort='main' if j<4 else 'stress',**r))
            Path('trials.json').write_text(json.dumps(rows,indent=1))
            print('Complete',name,n,len(rows),flush=True)
if __name__=='__main__':run()
