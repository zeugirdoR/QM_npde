"""Controlled dimension sweep. This density is constant within each four-bin grid cell."""
from pathlib import Path
import time,json
from collections import Counter
import numpy as np
import local,fast_control,tensor,bench
from roots import Grid
from matrix.mps import simulate
N=4096
RHO=.80

def sample(d,seed):
    rng=np.random.default_rng(seed)
    u=rng.integers(0,2,(N,d))
    v=u^(rng.random((N,d))<(1-RHO)/2)
    bits=np.concatenate([u,v],axis=1)
    return ((bits[:,::2]+2*bits[:,1::2])+rng.random((N,d)))/4

def exact(g):
    z=np.arange(g.M);y=z^(z>>g.d);p=np.ones(g.M)/g.M
    for j in range(g.d):p*=1+RHO*(1-2*((y>>j)&1))
    return p

def ordering(ids,m):
    # Blind greedy matching by absolute empirical bit correlation.
    b=(ids[:,None]>>np.arange(m))&1;w=2.*b-1
    w-=w.mean(axis=0)
    w/=np.maximum(1.e-16,np.linalg.norm(w,axis=0))
    v=abs(w.T@w)
    available=set(range(m));pairs=[]
    while available:
        _,i,j=min((-v[i,j],i,j) for i in available for j in available if i<j)
        pairs+=[(i,j)]
        available.remove(i);available.remove(j)
    return np.array(pairs).ravel()
def transform(ids,o):
    return ((ids[:,None]>>o)&1)@(1<<np.arange(len(o)))
def matched(g,X):
    ids=g.labels(X);o=ordering(ids,g.m)
    z=np.arange(g.M);p=np.ones(g.M)
    for i,j in o.reshape(-1,2):
        def labels(v):return ((v>>i)&1)+2*((v>>j)&1)
        p*=(np.bincount(labels(ids),minlength=4)+.5)[labels(z)]/(len(ids)+2)
    return p
def reordered(g,X):
    # Select the order on the training rows only. Freeze before looking at validation rows.
    ids=g.labels(X);o=ordering(ids[:3*len(ids)//4],g.m)
    labels=transform(ids,o)
    Z=(((labels[:,None]>>(2*np.arange(g.d)))&3)+.5)/4
    return Z,transform(np.arange(g.M),o),o
def H(p,q):return float(np.linalg.norm(np.sqrt(p)-np.sqrt(q))/np.sqrt(2.))
def stats(v):
    s=np.linalg.svd(v,compute_uv=False)**2;s/=s.sum()
    return [int(sum(s>1.e-18)),int(1+np.searchsorted(np.cumsum(s),.99))]
def one(d,seed):
    g=Grid(d,2);X=sample(d,seed);p=exact(g)
    assert np.isclose(p.sum(),1.)
    scores={};diag={}
    for k in ('compact','matched','tensor','shallow','deep','reordered'):
        t=time.perf_counter_ns()
        if k=='compact':q=fast_control.fit(g,X)
        elif k=='matched':q=matched(g,X)
        elif k=='tensor':q=tensor.fit(g,X)[0]
        else:
            if k=='reordered':
                Y,idx,o=reordered(g,X)
                correct=int(sum(abs(i-j)==d for i,j in o.reshape(-1,2)))
            else:Y=X;idx=slice(None)
            p0,seq,step,trace,_,_=bench.train(g,Y,1 if k=='shallow' else d)
            q=p0[idx]
        ms=(time.perf_counter_ns()-t)*1.e-6
        scores[k]={'ms':ms,'H':H(p,q)}
        if k in ('deep','reordered'):
            amp=local.forward(g,seq)
            diag[k]=dict(gates=len(seq),stop=step,amp_rank99=stats(amp.reshape(1<<d,-1)),caps={})
            for cap in [4,8,16,32,None]:
                r,info=simulate(seq,g.m,cap)
                delta=H(r,p0)
                if cap is None:assert delta<1.e-9
                diag[k]['caps'][str(cap)]=dict(H_vs_circuit=delta,H_vs_truth=H(p,r[idx]),peak=info['peak_bond'])
    return dict(d=d,seed=seed,recovered=correct,scores=scores,diag=diag,
                true_cut=stats(np.sqrt(p).reshape(1<<d,-1)))
def report(rows):
    for d in sorted(set(row['d'] for row in rows)):
        z=[r for r in rows if r['d']==d]
        print('d',d,'ntrials',len(z),'pairs recovered',sum(x['recovered'] for x in z),'of',d*len(z),'truth ranks',z[0]['true_cut'])
        print('Mean H',[(k,round(np.mean([r['scores'][k]['H'] for r in z]),6)) for k in z[0]['scores']])
        for k in ('deep','reordered'):
            print(k,'median training ms',np.median([r['scores'][k]['ms'] for r in z]),'median peak',np.median([r['diag'][k]['caps']['None']['peak'] for r in z]),'mean H vs exact caps 4,8,16,32',*[round(np.mean([r['diag'][k]['caps'][str(c)]['H_vs_circuit'] for r in z]),6) for c in [4,8,16,32]])
def run():
    r=[]
    for d in [2,4,6,8]:
        for i in range(4):
            r.append(one(d,7724100+100*d+i))
            Path('paired.json').write_text(json.dumps(r,indent=1))
            print('Complete',d,i,flush=True)
    report(r)
if __name__=='__main__':run()
