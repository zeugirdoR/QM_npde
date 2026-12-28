"""End-to-end measurement of exact estimators and optimistic device-host workloads."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import numpy as np,time,sys,json,platform
from collections import Counter
from pathlib import Path
import fourth as m,fast_gate,rewrite_gate,truth,turns as tr,study as sc,model,cubic,experiment,rewrite as r
from timing import gray,wiredepth
NAMES=('gradient','dual','cubic','proxy','shortproxy','previous','strict','short','dephased','cached','host','dhost','shost')
def bind(f,t):
    # Data-varying parameters of a reusable gate template. Return each mask once and include local angles.
    g=f.g;s=f.s;v=[]
    for j in reversed(range(g.m)):
        x=s.reshape(-1,2,1<<j);h=np.einsum('ijk,ijk->ij',x,x)
        a=2*np.arctan2(np.sqrt(h[:,1]),np.sqrt(h[:,0]))
        v.append(r.W(a)[gray(len(a))]/np.sqrt(len(a)))
    masks=np.array([z[1] for p,q,sig in f.pairs for z in (p,q)])
    v.append((np.pi*r.W(masks.astype(float))[:,gray(g.M)]/np.sqrt(g.M)).ravel())
    v.append(np.array([step[4] for step in f.spec(t)]))
    return np.concatenate(v)
def bench(row,g,cfg):
    n=row['n'];X=truth.data(row['case'],g,n,row['seed'])
    rng=np.random.default_rng(row['seed']+4119)
    W=np.load('weights_'+row['case']+'.npy');Q=rng.random((1024,g.d))
    f=m.learn(X,g.bits);t=cfg['strict'];u=cfg['short'];z=cfg['dephased']
    td=np.arccos((1-2*z)**.25);L=g.M*16384
    old=experiment.angles('coherent',g.d,sc.read('choice.json'))
    counts={k:rng.multinomial(L,q) for k,q in [('host',f.law(t)),('dhost',f.dephased(td)),('shost',f.law(u,'short'))]}
    counts['cached']=counts['host']
    times={k:[] for k in NAMES};inv={};dp={}
    for rep in range(8):
        for k in rng.permutation(NAMES):
            start=time.perf_counter_ns()
            src=tr.source(g,X)
            if k=='gradient':p=src[2]
            elif k=='dual':p=tr.Features(g,src).build(1.).shrink(.30,.20)
            elif k in ('cubic','previous'):
                F=r.fit_source(g,src)
                p=F.exact(*old) if k=='previous' else cubic.approx(F,*old)
            else:
                f=m.from_source(g,src)
                if k=='strict':p=f.law(t)
                elif k=='short':p=f.law(u,'short')
                elif k=='dephased':p=f.dephased(td)
                elif k=='proxy':p=f.proxy(cfg['proxy'])
                elif k=='shortproxy':p=m.normalize_positive(f.s**2+cfg['shortproxy']*m.short4(f))
                else:
                    if k=='cached':pars=bind(f,t)
                    elif k=='shost':ops=rewrite_gate.ops(g,f.s**2,f.spec(u,'short'))
                    else:ops=fast_gate.ops(f,td if k=='dhost' else t,record='all' if k=='dhost' else 'none')
                    h=counts[k]
                    if h.sum()!=L or h.min()<0 or h.shape!=(g.M,):raise ValueError
                    p=h/L
            result=model.query(g,p,Q)
            elapsed=(time.perf_counter_ns()-start)/1.e6
            if rep:times[k].append(elapsed)
            if k in ('host','dhost','shost'):
                if not rep:
                    inv[str(k)]=dict(Counter(v[0] for v in ops));dp[str(k)]=wiredepth(ops)
                    K=len(f.pairs);D=g.M
                    if k!='shost':assert inv[str(k)]['cx']==D-2+K*(8*D+68+12*g.d*(g.bits//2))+(16*K-1)*(k=='dhost')
                del ops
            elif k=='cached':assert len(pars)==g.M-1+2*len(f.pairs)*g.M+16*len(f.pairs)
            else:assert abs(truth.assess(p,W)['H']-row['res'][k])<1e-9
            assert min(result)>=0 and len(result)==1024
    print(row['case'],n,'ms',np.round([np.median(times[k]) for k in NAMES],3),flush=True)
    return dict(seed=row['seed'],case=row['case'],n=n,D=g.M,L=L,times=times,inventory=inv,depth=dp)
def report(rows):
    X=np.array([[np.median(z['times'][k]) for k in NAMES] for z in rows])
    for name,v in zip(NAMES,X.T):print(name,np.median(v),'min max',min(v),max(v),'faster than host,cached',sum(v<X[:,10]),sum(v<X[:,9]))
    for k in ('host','dhost','shost'):
        print(k,'p0 p50 p100 #gates,#cx,depth,total',*[np.percentile(v,[0,50,100]) for v in ([sum(r['inventory'][k].values()) for r in rows],[r['inventory'][k]['cx'] for r in rows],[r['depth'][k] for r in rows],[sum(r['inventory'][k].values())*r['L'] for r in rows])])
if __name__=='__main__':
    if '--read' in sys.argv:report(sc.read('runtime4.json'));sys.exit()
    print(platform.platform(),platform.python_version(),NAMES)
    rows=sc.read('results4.json');cfg=sc.read('choice4.json');out=[]
    for case,d,b in truth.CASES:
        for n in truth.SIZES:out.append(bench(next(z for z in rows if z['case']==case and z['n']==n),m.Grid(d,b),cfg))
    report(out)
    if '--save' in sys.argv:Path('runtime4.json').write_text(json.dumps(out,separators=(',',':')))
    else:
        for a,b in zip(out,sc.read('runtime4.json')):assert a['inventory']==b['inventory'] and a['depth']==b['depth']
