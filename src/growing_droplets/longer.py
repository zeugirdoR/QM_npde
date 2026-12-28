"""Exploratory training-budget check, same evenly spaced subset as the host replay."""
import time,json
import numpy as np
from pathlib import Path
import local,analyze,truth
from roots import Grid,validation_loss
def run():
    out=[]
    for name,n,rows in analyze.parts([r for r in analyze.read() if r['cohort']=='main']):
        g=Grid(rows[0]['d'],rows[0]['bits'])
        if n==truth.SIZES[0]:W=truth.continuous_weights(name,g)
        for r in rows[::8]:
            X=truth.data(name,g,n,r['seed'])
            start=time.perf_counter_ns()
            ids=g.labels(X);s=3*len(ids)//4;v=np.bincount(ids[s:],minlength=g.M)
            moves=local.STOPS+(128,256)
            loss=[(validation_loss(q,v),k) for k,q,_,_ in local.path(g,local.models(ids[:s],g.M),moves)]
            assert min(loss[:len(local.STOPS)])[1]==r['stop']
            k=min(loss)[1]
            _,q,_,_=local.solve(g,ids,k)
            ms=(time.perf_counter_ns()-start)*1.e-6
            ext=truth.assess(q,W)
            a={i:r['scores'][i] for i in ('deep','shallow','compact','tensor')};a['extended']=dict(**ext,ms=ms)
            out.append(dict(seed=r['seed'],law=name,N=n,stop=k,scores=a))
        print('Completed',name,n,len(out),flush=True)
        Path('longer.json').write_text(json.dumps(out,indent=1))
    report(out)
def report(out):
    for k in out[0]['scores']:print(k,analyze.vec(out,k).mean(),np.median(analyze.vec(out,k,'ms')))
    print('Extended minus original',analyze.interval(out,'extended','deep'))
    print('Extended minus compact',analyze.interval(out,'extended','compact'))
    print('Selected 256',sum(x['stop']==256 for x in out))
if __name__=='__main__':run()
