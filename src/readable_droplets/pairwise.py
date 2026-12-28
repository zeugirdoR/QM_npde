"""Exploratory pair-specific couplings using only pre-circuit jackknife information."""
import numpy as np,json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import study,trials,turns,readable as rd,read_test as ev,pair_scale
from experiment import average,comp,H
GRID=[(c,d) for c in (0.,.125,-.125,.25,-.25,.5,-.5,1.,-1.,2.,-2.) for d in (0.,.25,-.25,.5,-.5,1.,-1.,2.,-2.)]
def train(r):
    name=r['case'];_,d,b=next(v for v in trials.CASES if v[0]==name)
    g=rd.Grid(d,b);X,W=trials.sample(name,g,r['n'],r['seed']);src=turns.source(g,X)
    f=rd.encode(g,src)
    return f,drives(f,src[3]),W.mean(0)
def drives(f,folds):
    fluctuations=(folds-folds.mean(0))@f.R[1:].T
    norms=np.linalg.norm(fluctuations,axis=0)
    normalized=fluctuations/np.maximum(norms,1.e-14)
    corr=normalized.T@normalized
    reliability=np.divide(f.energy,f.energy+f.variance,out=np.zeros(f.n),where=f.energy+f.variance>0.)
    i,j=rd.ex.pairs(f.n).T
    return corr[i,j],reliability[i]-reliability[j]
def pulse(f,d,policy,grid):
    alpha,a,b=f.setting(policy)
    u,v=np.array(grid).T/(f.n-1)
    return alpha,a+np.outer(u,d[0]),b+np.outer(v,d[1])
def circuit(f,d,policy,extra):
    alpha,aa,bb=pulse(f,d,policy,[extra])
    return alpha,[(int(i),int(j),a,b) for (i,j),a,b in zip(rd.ex.pairs(f.n),aa[0],bb[0])]
def coherent(f,alpha,aa,bb):
    v=np.tile(pair_scale.initial(alpha),(len(aa),1))
    for k,(i,j) in enumerate(rd.ex.pairs(f.n)):
        z=v.reshape(len(aa),-1,2,1<<(j-i-1),2,1<<i)
        pair_scale.rotate(z[:,:,0,:,0,:],z[:,:,1,:,1,:],aa[:,k,None,None,None])
        pair_scale.rotate(z[:,:,1,:,0,:],z[:,:,0,:,1,:],bb[:,k,None,None,None])
    p=turns.walsh(v)**2
    m=turns.walsh(p)*np.sqrt(p.shape[1]);i,j=rd.upper(f.n)
    return m[:,np.r_[1<<np.arange(f.n),(1<<i)+(1<<j)]]
def independent(f,alpha,aa,bb,mode):
    x=np.tile(np.sin(2*alpha),(len(aa),1)).T;z=np.tile(np.cos(2*alpha),(len(aa),1)).T
    for k,(i,j) in enumerate(rd.ex.pairs(f.n)):
        a,b=aa[:,k],bb[:,k]
        u,v=np.cos(a+b),np.cos(a-b)
        if mode=='deph':x[i]*=u;x[j]*=v
        else:
            s,t=np.sin(a+b),np.sin(a-b);xy=x[i]*x[j]
            x[i],x[j]=u*x[i]+s*z[i]*x[j],v*x[j]+t*z[j]*x[i]
            z[i],z[j]=u*v*z[i]-s*t*z[j]-s*v*xy,u*v*z[j]-s*t*z[i]-u*t*xy
    return x.T
def dev(r):
    f,d,w=train(r);cfg=ev.policy();loss=lambda m:np.sqrt(np.maximum(0.,1.-np.sqrt(f.via_map(m))@w))
    m=coherent(f,*pulse(f,d,cfg['net'],GRID))
    ret=dict(net=loss(m),single=loss(rd.join(m[:,:f.n])))
    for mode in ('prod','deph'):ret[mode]=loss(rd.join(independent(f,*pulse(f,d,cfg[mode],GRID),mode)))
    return ret
def test(args):
    r,extra=args;f,d,w=train(r);cfg=ev.policy()
    m=coherent(f,*pulse(f,d,cfg['net'],[extra['net'],extra['single']]))
    q=dict(net=f.decode(m[0]),single=f.independent(m[1,:f.n]),matched_single=f.independent(m[0,:f.n]))
    alpha,edges=circuit(f,d,cfg['net'],extra['net'])
    assert max(abs(q['net']-f.measure(turns.walsh(pair_scale.evolve(alpha,edges))**2)))<1e-11
    for mode in ('prod','deph'):
        q[mode]=f.independent(independent(f,*pulse(f,d,cfg[mode],[extra[mode]]),mode)[0])
    q['matched']=f.independent(independent(f,*pulse(f,d,cfg['net'],[extra['net']]),'deph')[0])
    res={k:float(np.sqrt(max(0.,1.-np.sqrt(v)@w))) for k,v in q.items()}
    res.update(shared=r['res']['net'],quad=r['res']['quad'],dual=r['res']['dual'])
    return dict(case=r['case'],seed=r['seed'],n=r['n'],res=res)
def report(out):
    print('couplings',out['extra'])
    for stress in (False,True):
        w=[r for r in out['rows'] if r['case'].startswith('sign')==stress]
        print('STRESS' if stress else 'ORDINARY')
        for k in w[0]['res']:print(k,average(w,k),comp(w,'net',k))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('pairwise.json'));sys.exit()
    with ProcessPoolExecutor(6) as pool:
        z=list(pool.map(dev,study.read('development.json')[::6]))
        scores={k:np.mean([r[k] for r in z],0) for k in z[0]}
        extra={k:GRID[np.argmin(v)] for k,v in scores.items()}
        rows=list(pool.map(test,[(r,extra) for r in study.read('read_results.json')],chunksize=3))
    output=dict(extra=extra,means={k:v.tolist() for k,v in scores.items()},rows=rows)
    report(output)
    if '--save' in sys.argv:Path('pairwise.json').write_text(json.dumps(output))
    else:
        ref=study.read('pairwise.json')
        for r,s in zip(rows,ref['rows'],strict=True):assert r['seed']==s['seed'] and abs(r['res']['net']-s['res']['net'])<1e-9
