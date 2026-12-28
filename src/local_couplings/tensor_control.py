"""Supplementary classical rank-controlled estimator and fitted sampler checks."""
from pathlib import Path
import time,json
import numpy as np
import local,truth,mps,summarize
from roots import Grid,validation_loss

def trunc(x,rank):
    # Standard tensor-train SVD in ascending bit order, starting with the lowest bit.
    m=len(x).bit_length()-1
    y=x.reshape(1,-1)
    cores=[]
    for _ in range(m-1):
        a=y.reshape(y.shape[0],-1,2).transpose(0,2,1).reshape(y.shape[0]*2,-1)
        U,s,V=np.linalg.svd(a,full_matrices=False)
        r=min(rank,len(s));cores.append(U[:,:r].reshape(-1,2,r).transpose(1,0,2))
        y=s[:r,None]*V[:r]
    cores.append(y.T[:,:,None])
    v=mps.state(cores).ravel()
    return v*v/(v@v)
def fit(g,X):
    ids=g.labels(X);s=3*len(ids)//4;v=np.bincount(ids[s:],minlength=g.M)
    r=local.unrestricted(local.models(ids[:s],g.M))
    rank=min([1,2,3,4],key=lambda k:validation_loss(trunc(r,k),v))
    q=trunc(local.unrestricted(local.models(ids,g.M)),rank)
    return q,rank

def run():
    rows=summarize.read();out=[];rng=np.random.default_rng(5741)
    for name,d,b in truth.CASES:
        g=Grid(d,b);W=truth.continuous_weights(name,g)
        for r in [x for x in rows if x['law']==name]:
            X=truth.data(name,g,r['N'],r['seed'])
            times=[]
            for _ in range(3):
                start=time.perf_counter_ns();p,rank=fit(g,X)
                times.append((time.perf_counter_ns()-start)*1.e-6)
            k,q,seq,_=local.solve(g,g.labels(X),r['stop'])
            cores=mps.tensors(seq)
            start=time.perf_counter_ns()
            state=mps.state(mps.tensors(seq));table=(state**2).sum(axis=1)
            ms=(time.perf_counter_ns()-start)*1.e-6
            err=max(abs(table-q))
            right=mps.right_env(cores)
            for _ in range(4):
                x,a=mps.sample_path(cores,right,rng)
                err=max(err,abs(q[x]-a))
            assert err<1.e-10
            assert abs(truth.assess(q,W)['H']-r['scores']['joint']['H'])<1.e-7
            out.append(dict(seed=r['seed'],cohort=r['cohort'],rank=rank,ms=float(np.median(times)),
               mps_ms=ms,err=float(err),H=truth.assess(p,W)['H']))
        print(name,len(out),flush=True)
        Path('tensor.json').write_text(json.dumps(out,indent=1))
    report(rows,out)
def report(rows,out):
    assert [x['seed'] for x in out]==[x['seed'] for x in rows]
    print('Max error all MPS tests',max(r['err'] for r in out))
    for s in ('main','stress'):
        z=[r for r in rows if r['cohort']==s];p=[r for r in out if r['cohort']==s]
        for x,r in zip(z,p):x['scores']['tt']=r
        print(s,'TT mean H and median CPU ms',summarize.vec(z,'tt').mean(),np.median(summarize.vec(z,'tt','ms')))
        print('Local minus TT',summarize.interval(z,'joint','tt'))
        print('Local lower H, faster, joint',end=' ')
        a=summarize.vec(z,'joint')<summarize.vec(z,'tt');b=summarize.vec(z,'joint','ms')<summarize.vec(z,'tt','ms')
        print(a.sum(),b.sum(),(a&b).sum())
        print('MPS output-only median ms',np.median([r['mps_ms'] for r in p]))
if __name__=='__main__':run()
