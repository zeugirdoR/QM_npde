"""Fresh experiment with independently calibrated controls. All settings frozen in estimator.py."""
from pathlib import Path
import json,sys,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, estimator as est,turns as t,phase,truth,study as sc,echo
from roots import Grid
BASE=1087930193
MAIN=('coherent','dephased','gradient','echo','shrink')
def dist(a,b):return float(np.linalg.norm(np.sqrt(a)-np.sqrt(b))/np.sqrt(2))
def certificate(p,vertices):
    # A separating linear statistic, valid even if the least-squares problem is ill-conditioned.
    A=vertices[1:]-vertices[0]
    y=p-vertices[0]
    w=y-np.linalg.lstsq(A.T,y,rcond=1.e-9)[0]@A
    if np.ptp(w)<1.e-17:return 0.
    f=(w-w.min())/np.ptp(w)
    return float(max(0.,f@p-max(vertices@f)))

def test(g,X):
    E=est.setup(g,X);C=E.build(1.);F=est.fit(C);x,u,v,z,w=C.info()
    q=F.law();de=F.law('dephased');rev=F.law('reverse')
    assert max(abs(est.classical(C)-q))<1.e-12 and max(abs(de-est.dephased(C)))<1.e-12
    h=echo.protected_shifts(g,g.counts(X)/len(X),C.p,len(X))
    V=np.stack([C.p,(x-2*u)**2,(x-2*v)**2,(x-2*u-2*v+4*z)**2,(x-2*u-2*v+4*w)**2])
    T=E.build(.25);loop=T.loop(.75)
    ref=T.law(loop);tilt=C.loop(.75)
    fixed=C.law(phase.seq(*est.FIXED))
    probs=dict(coherent=q,dephased=de,gradient=C.p,pilot=E.pilot**2,
               echo=echo.mix(C.p,h),reverse=rev,
               fixed=fixed,fixed_deph=C.law(phase.seq(*est.FIXED),dephase=(1,)),
               opposite=C.law(phase.seq(*est.PAIR[:3]),np.pi-F.tilt),
               single=C.law(phase.seq(*est.SINGLE)),shrink=C.shrink(*est.SHRINK[1:]),
               loop=ref,loop_deph=T.law(loop,dephase=(1,2,3)),
               tilted=C.law(tilt,np.pi/4),tilted_deph=C.law(tilt,np.pi/4,(1,2,3)))
    emp=lambda a:1.-C.target@np.sqrt(a+1.e-10/len(a))
    rc=ref
    # Exact majorization witness against all positive mixtures of cell permutations.
    maj=float(np.max(np.cumsum(np.sort(q)[::-1]-np.sort(C.p)[::-1])))
    info=dict(comm=float(np.linalg.norm(z-w)),PQnorm=float(np.linalg.norm(w)),QPnorm=float(np.linalg.norm(z)),
          rankP=int(C.wp.sum()),rankQ=int(C.fq.sum()),order=dist(q,rev),interference=dist(q,de),
          loop_move=dist(rc,T.p),motion=dist(q,C.p),majorization=maj,convex_gap=certificate(q,V),
          empirical=emp(de)-emp(q),cosine=float(np.cos(F.tilt)),
          fit_gap=float(max(abs(q-est.classical(C)))), deph_gap=float(max(abs(de-est.dephased(C)))))
    return probs,info

def job(i):
    name,d,bits=truth.CASES[i];g=Grid(d,bits);W=truth.continuous_weights(name,g);a=W.mean(0)
    out=[];parts=[]
    for n in truth.SIZES:
        acc={k:np.zeros(g.M) for k in MAIN};scores={k:[] for k in MAIN}
        for j in range(48):
            seed=BASE+i*1000000+n+167*j
            X=truth.data(name,g,n,seed);p,info=test(g,X)
            H=lambda q:truth.assess(q,W)['H']
            res={k:H(q) for k,q in p.items()}
            for key in MAIN:acc[key]+=np.sqrt(p[key]);scores[key].append(res[key])
            rng=np.random.default_rng(seed+71487)
            for rate in (16,256,1024,4096,16384,65536):
                L=g.M*rate
                for method in ('coherent','dephased'):
                    hist=rng.multinomial(L,p[method],size=6)/L
                    res[method+str(rate)]=float(np.mean([H(v) for v in hist]))
            quad=lambda q:np.sqrt(np.maximum(0,1.-W@np.sqrt(q)))
            out.append(dict(case=name,n=n,seed=seed,res=res,info=info,quad=(quad(p['coherent'])-quad(p['dephased'])).tolist()))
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
    assert len({r['seed'] for r in rows})==len(rows)==576 and not {r['seed'] for r in rows}&{r['seed'] for r in sc.read('final_test.json')}
    print('N',len(rows),'mean H; coherent minus comparator, nominal 95% CI and W/T/L')
    for k in rows[0]['res']:
        print(k,'%.11f'%np.mean([r['res'][k] for r in rows]),*compare(rows,'coherent',k))
    for k,v in [('loop','gradient'),('loop','loop_deph'),('tilted','gradient'),('tilted','tilted_deph'),('fixed','fixed_deph'),('dephased','gradient')]:
        print(k,'minus',v,*compare(rows,k,v))
    for k in MAIN:
        a=[r for r in parts if r['method']==k]
        print(k,'H2, noise, discrepancy, grid',*[np.mean([r[z] for r in a]) for z in ('h2','noise','bias','grid')])
    print('diagnostics min, mean, median, max, count > 1e-10')
    for k in rows[0]['info']:
        x=np.array([r['info'][k] for r in rows]);print(k,min(x),x.mean(),np.median(x),max(x),sum(x>1.e-10))
    print('quadrature SE vs dephased',np.std(np.mean([r['quad'] for r in rows],0),ddof=1)/np.sqrt(8))
    for name,*_ in truth.CASES:
        z=[r for r in rows if r['case']==name]
        print(name,'comm',sum(r['info']['comm']>1.e-10 for r in z),'vs deph',*compare(z,'coherent','dephased'),'vs grad',*compare(z,'coherent','gradient'))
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
