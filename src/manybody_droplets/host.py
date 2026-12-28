"""Parameterized compact-channel controller. Replay assumes instant, noiseless transport.
Angles that appear unchanged across exposures are computed once per basis.
"""
from collections import Counter
import json,time
from pathlib import Path
import numpy as np
from math import sqrt
import quantum as q,bath,truth,fast_control
from roots import validation_loss,Grid,fwht
SHOT=65536

def axes(g):
    result={}
    for b in ('haar','cosine'):
        inv,sign=q.real_inverse(g.bits,b)
        s=np.ones(g.M)
        for j in range(g.d):s*=sign[(np.arange(g.M)>>(j*g.bits))&(g.B-1)]
        result[b]=s
    return result

def driver(g,X,signs,returns,shots=SHOT):
    tr,v,n=g.split(X)
    order=q.gray(g.m)[0];programs=[]
    def plan(n,choices):
        b=bath.pilot(n);standard=q.state_angles(b)
        packed={}
        for basis,a in choices:
            if basis=='none':
                programs.append((basis,standard,None));continue
            if basis not in packed:
                c=bath.F(g,basis,b)
                if basis=='fourier':params=standard
                elif basis=='walsh':params=q.state_angles(c)
                else:params=q.state_angles(signs[basis]*c)
                packed[basis]=(params,abs(c)**2)
            params,p=packed[basis]
            s=bath.survival(p,bath.exposure(g,n.sum(),a))
            beta=fwht(2*np.arccos(np.clip(s,0.,1.)))[order]/g.M
            programs.append((basis,params,beta))
    def read():
        h=next(returns)
        if h.shape!=(g.M,) or h.dtype.kind not in ('i','u') or h.min()<0 or h.sum()!=shots:
            raise ValueError('Missing or invalid raw counts')
        return h
    choices=[('none',0.)]+[(b,x) for b in bath.BASES for x in bath.CUTOFFS]
    plan(tr,choices)
    best=min(choices,key=lambda k:validation_loss((read()+.5)/(shots+.5*g.M),v))
    plan(n,[best])
    return read()/shots,best,programs

def record(g,X,seed):
    tr,v,n=g.split(X)
    rng=np.random.default_rng(seed+5);tape=[];low=np.inf
    for key,p in bath.path(g,tr):
        counts=rng.multinomial(SHOT,p/p.sum());tape.append(counts)
        loss=validation_loss((counts+.5)/(SHOT+g.M*.5),v)
        if loss<low:low=loss;best=key
    p=bath.predict(g,n,best)
    tape.append(rng.multinomial(SHOT,p/p.sum()))
    return tape

def cost(g):
    n=np.arange(g.M)+1
    K={}
    for basis in ('none',)+bath.BASES:
        width,seq,m=q.compressed(g,n,(basis,1.1))
        K[basis]=dict(Counter(tag for tag,a,w in seq),width=width)
    return K

def run():
    data=json.loads(Path('trials.json').read_text());logs=[]
    for law,d,b in truth.CASES:
        g=Grid(d,b);signs=axes(g);gate=cost(g)
        for r in [x for x in data if x['law']==law]:
            X=truth.data(law,g,r['N'],r['seed'])
            tape=record(g,X,r['seed']);rng=np.random.default_rng(r['seed']+31)
            methods=['host','fast','marginal'];clocks={k:[] for k in methods}
            for rep in range(3):
                for k in rng.permutation(methods):
                    start=time.perf_counter_ns()
                    if k=='host':p,chosen,programs=driver(g,X,signs,iter(tape))
                    elif k=='fast':f=fast_control.fit(g,X)
                    else:exact=bath.fit(g,X)
                    clocks[k].append((time.perf_counter_ns()-start)*1.e-6)
            assert np.all(p*SHOT==tape[-1]) and list(chosen)==r['shot_rule']
            assert len(programs)==18
            cnt=Counter()
            for basis,_,_ in programs:
                cnt.update({k:v*SHOT for k,v in gate[basis].items() if k!='width'})
            logs.append(dict(seed=r['seed'],cohort=r['cohort'],clocks=clocks,
                gates=dict(cnt),width=2*g.m+1))
        print('Completed',law,len(logs),flush=True)
    Path('host.json').write_text(json.dumps(logs,indent=1))
    summarize(logs)
def summarize(logs):
    group=[x for x in logs if x['cohort']=='main']
    speeds={k:np.array([np.median(x['clocks'][k]) for x in group]) for k in group[0]['clocks']}
    print('Median ms',[(k,np.median(a)) for k,a in speeds.items()])
    print('Host faster than compact classical',sum(speeds['host']<speeds['fast']),'and than direct contraction',sum(speeds['host']<speeds['marginal']))
    print('Median width',np.median([r['width'] for r in group]))
    for gate in ('cx','ccx','ry','cu1'):
        print('Median compact',gate,'executions',np.median([x['gates'].get(gate,0) for x in group]))
if __name__=='__main__':run()
