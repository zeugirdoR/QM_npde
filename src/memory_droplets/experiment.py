"""Paired continuous Hellinger evaluation using ordinary samples and no quantum feedback."""
from pathlib import Path
import json,sys,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, estimator as est,turns as tr,truth,study as sc,echo,population as m
from roots import Grid
from settings import A,T,AD,TD,INDEPENDENT,SHARED,SHRINK
BASE=478226053
MAIN=('coherent','dephased','independent','gradient','overlap','echo','dual')
RATES=(16,256,1024,4096,16384,65536)
def dist(a,b):return float(np.linalg.norm(np.sqrt(a)-np.sqrt(b))/np.sqrt(2))
def test(g,X):
    E=est.setup(g,X);C=E.build(1.);c=tr.walsh(C.s);d=g.d
    r=m.support(g)*C.wp
    F=m.grouped(c,r,d)
    K=m.gram(d,A,T)
    q=m.law(F,K)
    rev=m.law(F,m.gram(d,A,T,True))
    md=m.law(F,m.gram(d,A,T,False,True))
    de=m.law(F,m.gram(d,AD,TD,False,True))
    ind=m.law(F,m.independent(d,INDEPENDENT))
    shared=m.law(F,m.shared(d,SHARED))
    y=F[0]+SHRINK*(C.s-F[0]);shrink=y*y/(y@y)
    h=echo.protected_shifts(g,g.counts(X)/len(X),C.p,len(X))
    matched=K[0]@F;first=matched**2/(matched@matched)
    # Retain K[0,r] and replace the rest with the rank-two coplanar completion.
    residual=np.sqrt(np.maximum(0,1.-np.clip(K[0],-1,1)**2));residual[0]=0.
    two=matched**2+(residual@F)**2
    assert abs(np.sum(two)-1)<1e-10
    prob=dict(coherent=q,matched=md,dephased=de,reverse=rev,independent=ind,shared=shared,
              onebasis=shrink,gradient=C.p,pilot=E.pilot**2,echo=echo.mix(C.p,h),
              overlap=est.classical(C),dual=C.shrink(*est.SHRINK[1:]),aligned=first,two=two)
    # An independent propagation, with memory kept up to the final trace.
    direct=m.explicit(c,r,d,A,T)
    dev=float(max(abs(q-direct)))
    assert dev<2.e-12
    tau=float(1-matched@matched)
    assert dist(first,q)**2<=1.-np.sqrt(1.-tau)+1.e-11
    inf=dict(order=dist(q,rev),deph=dist(q,md),movement=dist(q,C.p),direct_error=dev,
             groups=int(len(np.unique(r[abs(c)>1e-11]))),selected=float(c[C.wp]@c[C.wp]),
             tau=tau,approx=dist(q,first),two=dist(q,two))
    return prob,inf
def job(i):
    name,d,bits=truth.CASES[i];g=Grid(d,bits);W=truth.continuous_weights(name,g);a=W.mean(0)
    out=[];parts=[]
    for n in truth.SIZES:
        acc={k:np.zeros(g.M) for k in MAIN};scores={k:[] for k in MAIN}
        for j in range(48):
            seed=BASE+i*1000000+n+137*j
            X=truth.data(name,g,n,seed);p,info=test(g,X)
            H=lambda q:truth.assess(q,W)['H']
            res={k:H(q) for k,q in p.items()}
            for key in MAIN:acc[key]+=np.sqrt(p[key]);scores[key].append(res[key])
            rng=np.random.default_rng(seed+71487)
            for rate in RATES:
                L=g.M*rate
                for method in ('coherent','dephased'):
                    hist=rng.multinomial(L,p[method],size=6)/L
                    res[method+str(rate)]=float(np.mean([H(v) for v in hist]))
            quad=lambda q:np.sqrt(np.maximum(0,1.-W@np.sqrt(q)))
            out.append(dict(case=name,n=n,seed=seed,res=res,info=info,quad={k:(quad(p['coherent'])-quad(p[k])).tolist() for k in ('dephased','dual','overlap','two')}))
        for key in MAIN:
            b=acc[key]/48;noise=.5*(1.-b@b);bias=.5*np.sum((a-b)**2);grid=.5*(1.-a@a)
            h2=float(np.mean(np.square(scores[key])))
            assert abs(h2-noise-bias-grid)<1.e-11
            parts.append(dict(case=name,n=n,method=key,noise=noise,bias=bias,grid=grid,h2=h2))
    return out,parts
def compare(rows,k,base):
    x=np.array([r['res'][k]-r['res'][base] for r in rows])
    return sc.interval(rows,k,base),[int(sum(x<-1.e-12)),int(sum(abs(x)<=1.e-12)),int(sum(x>1.e-12))]
def report(rows,parts):
    assert len({r['seed'] for r in rows})==len(rows)==576 and not {r['seed'] for r in rows}&{r['seed'] for r in sc.read('development.json')}
    print('N',len(rows),'mean H; coherent minus comparator, nominal 95% CI and W/T/L')
    for k in rows[0]['res']:print(k,'%.11f'%np.mean([r['res'][k] for r in rows]),*compare(rows,'coherent',k))
    for k in MAIN:
        a=[r for r in parts if r['method']==k]
        print(k,'H2, noise, discrepancy, grid',*[np.mean([r[z] for r in a]) for z in ('h2','noise','bias','grid')])
    print('diagnostics min, mean, median, max, count > 1e-10')
    for k in rows[0]['info']:
        x=np.array([r['info'][k] for r in rows]);print(k,min(x),x.mean(),np.median(x),max(x),sum(x>1.e-10))
    for k in rows[0]['quad']:print('quadrature SE vs',k,np.std(np.mean([r['quad'][k] for r in rows],0),ddof=1)/np.sqrt(8))
    for name,*_ in truth.CASES:
        z=[r for r in rows if r['case']==name]
        print(name,'vs deph',*compare(z,'coherent','dephased'),'vs grad',*compare(z,'coherent','gradient'),'vs dual',*compare(z,'coherent','dual'))
    for rate in RATES:
        print(rate,'finite-shot minus gradient, dual, same-budget dephased',*[sc.interval(rows,'coherent'+str(rate),k) for k in ('gradient','dual','dephased'+str(rate))])
if __name__=='__main__':
    if '--read' in sys.argv:report(sc.read('results.json'),sc.read('parts.json'));sys.exit()
    tic=time.perf_counter();rows=[];parts=[]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for a,b in pool.map(job,range(6)):
            rows+=a;parts+=b;print(a[0]['case'],len(rows),time.perf_counter()-tic,flush=True)
    report(rows,parts)
    for path,data in [('results.json',rows),('parts.json',parts)]:
        if '--save' in sys.argv:Path(path).write_text(json.dumps(data,separators=(',',':')))
        else:
            orig=sc.read(path);assert len(data)==len(orig)
            for a,b in zip(orig,data):
                if 'seed' in a:assert a['seed']==b['seed'] and max(abs(a['res'][k]-b['res'][k]) for k in a['res'])<1.e-9
                else:assert abs(a['h2']-b['h2'])<1.e-9
