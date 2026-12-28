"""Additional checks motivated by the main profile. Repeated data and new seeds are kept separate."""
import numpy as np
from collections import Counter
from scipy.stats import t
from pathlib import Path
import json,time
from roots import Grid,validation_loss
import local,truth,fast_control,challenger,transient,summarize,tensor_control
S=65536
LONG=local.STOPS+(128,256)
def fit(g,X,W,seed,repeat=False):
    start=time.perf_counter_ns()
    ids=g.labels(X);s=3*len(ids)//4;v=np.bincount(ids[s:],minlength=g.M)
    rng=np.random.default_rng(seed+53)
    vals=[];shotvals=[]
    for step,q,_,tr in local.path(g,local.models(ids[:s],g.M),LONG):
        vals.append((validation_loss(q,v),step))
        if repeat and step<=64:
            n=rng.multinomial(S,q/q.sum());shotvals.append((validation_loss((n+.5)/(S+.5*g.M),v),step))
    top=min(vals)[1];short=min(vals[:len(local.STOPS)])[1]
    ks={top,short}
    if repeat:sampled=min(shotvals)[1];ks.add(sampled)
    outputs={j:q for j,q,seq,tr in local.path(g,local.models(ids,g.M),sorted(ks))}
    elapsed=(time.perf_counter_ns()-start)*1.e-6
    scores={k:truth.assess(outputs[j],W) for k,j in [('extended',top),('joint',short)]}
    if repeat:
        q=outputs[sampled]
        out=rng.multinomial(S,q/q.sum());assert out.sum()==S
        scores['shots']=truth.assess(out/S,W)
        for k,f in [('fast',fast_control.fit),('tt',lambda g,X:tensor_control.fit(g,X)[0]),('spectral',challenger.fit),('transient',transient.fit)]:
            scores[k]=truth.assess(f(g,X),W)
    return dict(seed=seed,N=len(X),stop=top,orig_stop=short,scores=scores,ms=elapsed)
def report(r):
    for k in ('reuse','fresh'):
        z=[x for x in r if x['group']==k]
        print(k,len(z),'selected sweeps',Counter(x['stop'] for x in z))
        for m in z[0]['scores']:
            print(m,'mean H',summarize.vec(z,m).mean())
        if k=='reuse':
            print('Extended vs original and vs fast',summarize.interval(z,'extended','joint'),summarize.interval(z,'extended','fast'))
            for name,n,tbl in summarize.parts(z):
                print(name,n,summarize.vec(tbl,'extended').mean())
        else:
            for m in ('joint','extended','shots'):
                for ref in ('fast','tt','spectral','transient'):
                    D=summarize.vec(z,m)-summarize.vec(z,ref)
                    hw=t.ppf(.975,len(z)-1)*D.std(ddof=1)/np.sqrt(len(z))
                    print(m,'minus',ref,'mean, 95% CI, wins',D.mean(),D.mean()-hw,D.mean()+hw,sum(D<0))
def run():
    out=[];r=summarize.read()
    for name,d,b in truth.CASES[:4]:
        g=Grid(d,b);W=truth.continuous_weights(name,g)
        if name=='mixture':
            for i in range(64):
                seed=359010000+i
                v=fit(g,truth.data(name,g,4096,seed),W,seed,True)
                out.append(dict(law=name,group='fresh',**v))
        for z in [x for x in r if x['law']==name]:
            v=fit(g,truth.data(name,g,z['N'],z['seed']),W,z['seed'])
            assert v['orig_stop']==z['stop'] and abs(v['scores']['joint']['H']-z['scores']['joint']['H'])<1.e-8
            v['scores']['fast']=z['scores']['fast']
            out.append(dict(law=name,group='reuse',**v))
        Path('followup.json').write_text(json.dumps(out,indent=1))
        print(name,len(out),flush=True)
    report(out)
if __name__=='__main__':run()
