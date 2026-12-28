"""Matched classical square-root FFT control and replication on 288 disjoint observation sets."""
from pathlib import Path
import sys,time,json
import numpy as np
from scipy.fft import fftn,ifftn
import scales as sc,truth,study,hybrid,strong,fast_control
from roots import Grid
def roots(g,p,policies):
    shape=(g.B,)*g.d
    v=ifftn(np.sqrt(p).reshape(shape)).ravel()
    w=policies[:,sc.bands(g)]*v
    r=fftn(w.reshape((-1,)+shape),axes=tuple(range(1,g.d+1))).real.reshape(-1,g.M)**2
    r/=r.sum(axis=1,keepdims=True)
    r[abs(r-p).sum(1)<=1.e-12]=p
    return r
def classical(g,X):
    p,q,rule,tr,va,n=strong.split(g,X)
    A=np.vstack([p,roots(g,p,sc.policies(g,tr))])
    score=sc.score(A,va/va.sum());j=int(np.flatnonzero(score<=score.min()+1.e-12)[0])
    if not j:return q,j
    return roots(g,q,sc.policies(g,n)[[j-1]])[0],j
def timed(g,X,seed):
    Q=np.random.default_rng(seed+2931).random((1024,g.d));a=[]
    for i in range(6):
        start=time.perf_counter_ns();q,j=classical(g,X);v=study.query(g,q,Q)
        ms=(time.perf_counter_ns()-start)*1.e-6
        if i:a.append(ms)
        assert min(v)>=0 and abs(sum(q)-1)<1.e-10
    return a
def run():
    out=[];times=[];start=time.time();old=json.loads(Path('ablate.json').read_text())
    for i,(case,d,b) in enumerate(truth.CASES):
        g=Grid(d,b);W=truth.continuous_weights(case,g)
        H=lambda y:truth.assess(y,W)['H']
        for N in truth.SIZES:
            for j in range(24):
                src=old[len(out)];X=truth.data(case,g,N,src['seed']);q0,j0=classical(g,X)
                assert j0==src['picks']['root_fft'] and abs(H(q0)-src['res']['root_fft'])<1e-10
                if not j:times.append(timed(g,X,src['seed']))
                seed=901321200+100000*i+N+23*j
                X=truth.data(case,g,N,seed)
                q,l=classical(g,X);a,k=hybrid.fit(g,X)
                c=fast_control.fit(g,X)
                y=dict(selector=H(c),root=H(q),scaled=H(a))
                diff=np.sqrt(np.maximum(0,1-W@np.sqrt(a)))-np.sqrt(np.maximum(0,1-W@np.sqrt(q)))
                out.append(dict(case=case,n=N,seed=seed,root=l,scaled=k,res=y,quad_diff=diff.tolist()))
        print(case,len(out),round(time.time()-start,2),flush=True)
    return out,times
def report(out,times):
    print('Classical root ms on 12 original strata',np.median(times,axis=1),np.median(np.median(times,axis=1)))
    print('H and differences from classical root')
    for k in out[0]['res']:print(k,np.mean([r['res'][k] for r in out]),study.interval(out,k,'root'))
    delta=np.array([r['res']['scaled']-r['res']['root'] for r in out])
    print('AB wins ties losses',sum(delta< -1e-12),sum(abs(delta)<=1.e-12),sum(delta>1.e-12))
    for case,d,b in truth.CASES:
        rows=[a for a in out if a['case']==case]
        print(case,study.interval(rows,'scaled','root'))
    quad=np.array([r['quad_diff'] for r in out]).mean(0)
    print('mean AB minus root, evaluated separately for each quadrature replicate',quad,'SE',np.std(quad,ddof=1)/np.sqrt(8))
if __name__=='__main__':
    path=Path('replicate.json')
    if '--read' in sys.argv:report(*json.loads(path.read_text()));sys.exit()
    out,times=run();report(out,times)
    if '--save' in sys.argv:path.write_text(json.dumps([out,times],separators=(',',':')))
    else:
        prev=json.loads(path.read_text())[0];assert len(prev)==len(out)
        for a,b in zip(prev,out):
            assert all(a[k]==b[k] for k in ('seed','scaled','root'))
            assert max(abs(b['res'][k]-v) for k,v in a['res'].items())<1.e-10
