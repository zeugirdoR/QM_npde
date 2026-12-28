"""Independent draw benchmark. Masks and angles are frozen before truth evaluation."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,time,sys,json
import fourth as m,rewrite as r,truth,study as sc,turns as tr,cubic,experiment
from experiment import H,average,comp
from dataclasses import replace
BASE=1591381901
RATES=(256,4096,16384,65536)
def evaluate(X,g,config):
    src=tr.source(g,X);f=m.from_source(g,src);s=f.s
    t=config['strict'];u=config['short']
    V=m.strict_state(f,t);q=np.sum(V**2,0)
    short=f.law(u,'short')
    opp=f.law(t,orient=-1);fixed=replace(f,pairs=[(p,z,1) for p,z,e in f.pairs]).law(t)
    Y=m.reflection_table(f)
    ctrl=lambda x:m.deph_law(Y,x)
    short4=m.short4(f)
    angles=experiment.angles('coherent',g.d,sc.read('choice.json'))
    old=r.fit_source(g,src)
    C=tr.Features(g,src).build(1.)
    full=m.from_source(g,src,limit=g.d).law(t) if g.d>3 else q
    p=dict(strict=q,short=short,matched=ctrl(m.phi(t)),block=ctrl(np.sin(t)**4),
        dephased=ctrl(config['dephased']),shortmatched=ctrl(np.sin(u/2)**2),
        proxy=f.proxy(config['proxy']),matchedproxy=f.proxy(4*t**4),
        shortproxy=m.normalize_positive(s*s+config['shortproxy']*short4),
        shortmatchedproxy=m.normalize_positive(s*s+u**4*short4),
        fixed=fixed,reverse=opp,even=.5*(q+opp),full=full,
        gradient=s*s,pilot=src[0]**2,dual=C.shrink(.30,.20),previous=old.exact(*angles),cubic=cubic.approx(old,*angles),
        weak=f.law(t/2),weaker=f.law(t/4))
    true4=8*s*f.tangent
    err=lambda v,h:float(np.linalg.norm((v-s*s)/h**4-true4))
    R=[err(v,h) for v,h in ((q,t),(p['weak'],t/2),(p['weaker'],t/4))]
    info=dict(norm4=float(np.linalg.norm(true4)),err_t=R[0],err_half=R[1],err_quarter=R[2],
              signal=float(.5*np.sum(abs(q-s*s))),odd=float(.5*np.sum(abs(q-opp))),
              difference=H(q,p['matched']),block_effect=H(q,p['block']),
              moved=H(q,p['gradient']),proxy_distance=H(q,p['matchedproxy']),
              leakage=float(np.sum(V[1:]**2)),short4=float(np.linalg.norm(short4)),
              selected=[int(z[0][2]) for z in f.pairs])
    return p,info
def job(task):
    i,n,off=task;name,d,b=truth.CASES[i];g=m.Grid(d,b)
    W=np.load('weights_'+name+'.npy');w=W.mean(0);cfg=sc.read('choice4.json')
    rows=[]
    for j in range(off,off+4):
        seed=BASE+1000000*i+n+163*j
        X=truth.data(name,g,n,seed)
        p,info=evaluate(X,g,cfg)
        res={k:truth.assess(z,W)['H'] for k,z in p.items()}
        vH=lambda q:np.sqrt(np.maximum(0.,1.-W@np.sqrt(q)))
        uncertainty={k:(vH(p['strict'])-vH(p[k])).tolist() for k in ('gradient','dephased','cubic','short')}
        rng=np.random.default_rng(seed+55131)
        for rate in RATES:
            L=rate*g.M
            for k in ('strict','short','dephased'):
                hist=rng.multinomial(L,p[k],size=6)/L
                res[k+str(rate)]=float(np.mean(np.sqrt(np.maximum(0,1-np.sqrt(hist)@w))))
        rows.append(dict(seed=seed,n=n,case=name,res=res,info=info,quad=uncertainty))
    return rows
def report(rows):
    assert len({r['seed'] for r in rows})==len(rows)==576
    assert not {r['seed'] for r in rows}&{r['seed'] for r in sc.read('development.json')}
    print('mean H; strict minus comparator with paired 95% CI and W/T/L')
    for k in rows[0]['res']:
        if k[-1].isdigit():continue
        print(k,'%.11f'%average(rows,k),*comp(rows,'strict',k))
    for k in ('shortmatched','shortproxy','dephased','dual','cubic','previous','gradient'):
        print('short minus',k,*comp(rows,'short',k))
    for k in ('strict','short','dephased','gradient','cubic','dual'):
        print('mean H2',k,np.mean([r['res'][k]**2 for r in rows]))
    for k in rows[0]['info']:
        if k=='selected':continue
        x=np.array([r['info'][k] for r in rows])
        print(k,'mean median max count>1e-10',x.mean(),np.median(x),max(x),sum(x>1.e-10))
    for rate in RATES:
        s=str(rate)
        print(rate,'strict,short,dep',*[average(rows,k+s) for k in ('strict','short','dephased')],'vs dep, cubic',*[sc.interval(rows,'strict'+s,k) for k in ('dephased'+s,'cubic')])
    for k in rows[0]['quad']:print('quadrature SE',k,np.std(np.mean([r['quad'][k] for r in rows],0),ddof=1)/np.sqrt(8))
    for law,*_ in truth.CASES:
        z=[r for r in rows if r['case']==law]
        print(law,'vs grad, dep, cubic',*[sc.interval(z,'strict',k) for k in ('gradient','dephased','cubic')])
    for n in truth.SIZES:
        z=[r for r in rows if r['n']==n]
        print(n,'vs grad, dep, cubic',*[sc.interval(z,'strict',k) for k in ('gradient','dephased','cubic')])
if __name__=='__main__':
    if '--read' in sys.argv:report(sc.read('results4.json'));sys.exit()
    tic=time.perf_counter();rows=[]
    with ProcessPoolExecutor(max_workers=10) as pool:
        tasks=[(i,n,off) for i in (3,1,2,5,4,0) for n in truth.SIZES for off in range(0,48,4)]
        for fut in as_completed([pool.submit(job,t) for t in tasks]):
            rows+=fut.result()
            if len(rows)%48==0:print(len(rows),round(time.perf_counter()-tic,2),flush=True)
    rows.sort(key=lambda z:z['seed']);report(rows)
    if '--save' in sys.argv:Path('results4.json').write_text(json.dumps(rows,separators=(',',':')))
    else:
        for a,b in zip(rows,sc.read('results4.json')):
            assert a['seed']==b['seed'] and max(abs(v-b['res'][k]) for k,v in a['res'].items())<1.e-9
