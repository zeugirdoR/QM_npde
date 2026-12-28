"""Fresh paired tests, all angles frozen. One row = one independently generated dataset."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import sys,json
import numpy as np
import overlap as o,study,trials,truth,turns,network as nw,fast_control,model
from experiment import average,comp
BASE=2615089013
RATES=(16,256,4096,65536)
@lru_cache(None)
def policy(n=0):return study.read('net_policy.json')[str(n)]
def tv(a,b):return float(.5*np.sum(abs(a-b)))
def fit_all(X,g):
    cfg=policy();sep=policy(len(X))
    src=turns.source(g,X);p=src[2];N,P=nw.from_source(g,src)
    T=N.pulse(*cfg['net']);C=o.Cuts(p,o.split(g.d,g.bits))
    q=dict(net=N.coherent(*cfg['net']),deph=N.dephased(*cfg['deph']),matched=N.dephased(*cfg['net']),
        reverse=N.reverse(*cfg['net']),phase=N.phase(*cfg['phase']),root=N.pool(*cfg['root']),
        pool=N.pool(*cfg['pool'],False),dual=P.shrink(*cfg['dual']),pilot=p,selector=fast_control.fit(g,X),
        prior=C.walk(.0325,5*np.pi/16),quad=o.positive(p+.08**2*o.diag_phase2(C)),
        separate=N.coherent(*sep['net']),sepdeph=N.dephased(*sep['deph']),sepphase=N.phase(*sep['phase']),
        seproot=N.pool(*sep['root']),seppool=N.pool(*sep['pool'],False),sepdual=P.shrink(*sep['dual']),
        flip=N.coherent(cfg['net'][0],-cfg['net'][1]),uniform=N.dephased(np.pi*g.d/4,np.pi*g.d/4))
    for name,v in q.items():q[name]=nw.law(v)
    F=nw.factor(N.X,T);e=np.linalg.eigvalsh(F.conj().T@F)
    err=max(abs(q['net']-(abs(F)**2).sum(1)));assert err<1.e-11
    B=(N.X**2).T;y=q['net'];r=y-B@np.linalg.lstsq(B,y,rcond=1.e-12)[0]
    # Numerically rigorous up to the errors in computing scalar products.
    gap=float(max(0.,r@y-max(r@B))/max(np.ptp(r),1.e-18))
    if gap>tv(y,q['matched'])+1.e-11:raise ArithmeticError('separation exceeds a valid upper bound')
    G=N.G
    order=q['reverse']
    # leading term differs only through the order of the double commutators
    z=np.zeros(g.M);x=N.X[0]
    for j in range(1,len(N.X)):
        for i in range(1,j):
            z+=T[i-1]*T[j-1]*G[i,j]*(G[i,0]*N.X[j]-G[j,0]*N.X[i])
    prediction=-2*x*z
    obs=y-order
    small=lambda a: N.coherent(*(a*np.array(cfg['net'])))-N.reverse(*(a*np.array(cfg['net'])))
    vals=[.5*np.abs(small(a)-prediction*a*a).sum() for a in (.1,.05)]
    info=dict(order=tv(y,order),matched=tv(y,q['matched']),flip=tv(y,q['flip']),shift=tv(y,p),
        phase=tv(y,q['phase']),gap=gap,rank=int(sum(e>1.e-12)),cap=len(G),outside=float(max(0.,1-e[-1])),
        error=float(err),full_error=tv(obs,prediction),weak_error=vals[0],half_error=vals[1])
    return q,info
def job(params):
    i,n,j0=params;name,d,b=trials.CASES[i];g=nw.Grid(d,b);rows=[]
    for j in range(j0,j0+4):
        seed=BASE+1000000*i+n+163*j
        X,W=trials.sample(name,g,n,seed)
        q,info=fit_all(X,g);w=W.mean(0)
        loss=lambda a:np.sqrt(np.maximum(0.,1.-np.sqrt(a)@w))
        res={k:float(loss(v)) for k,v in q.items()}
        qloss=lambda a:np.sqrt(np.maximum(0.,1.-W@np.sqrt(a)))
        quad={k:(qloss(q['net'])-qloss(q[k])).tolist() for k in ('phase','deph','matched','root','pool','dual','prior','quad')}
        rng=np.random.default_rng(seed+280178)
        for rate in RATES:
            count=rate*g.M
            for key in ('net','deph','matched'):
                c=rng.multinomial(count,q[key],size=6)
                res[key+'_'+str(rate)]=float(loss(c/count).mean())
        rows.append(dict(case=name,n=n,seed=seed,res=res,info=info,quad=quad))
    return rows
def report(rows):
    seeds={r['seed'] for r in rows}
    assert len(rows)==len(seeds)==768 and not seeds&set(study.read('excluded.json'))
    for stress in (False,True):
        w=[r for r in rows if r['case'].startswith('sign')==stress]
        print('\n','STRESS' if stress else 'ORDINARY',len(w),'H, coherent - comparator, 95% paired CI, W/T/L, mean H2')
        for k in w[0]['res']:
            if k.split('_')[-1].isdigit():continue
            v,c=comp(w,'net',k)
            print(k,'%.11f'%average(w,k),v,c,'%.10f'%np.mean([r['res'][k]**2 for r in w]))
        for k in ['sepdeph','sepphase','sepdual','seppool','seproot']:
            print('separate minus',k,*comp(w,'separate',k))
        for rate in RATES:
            names=[s+'_'+str(rate) for s in ('net','deph','matched')]
            print('shot',rate,*[average(w,k) for k in names],'vs phase',study.interval(w,names[0],'phase'),'vs deph',study.interval(w,names[0],names[1]))
        for k in w[0]['info']:
            z=np.array([r['info'][k] for r in w])
            print(k,'mean median max count>1e-10',z.mean(),np.median(z),max(z),sum(z>1e-10))
        for k in w[0]['quad']:
            print('quad SE',k,np.std(np.mean([r['quad'][k] for r in w],0),ddof=1)/np.sqrt(8))
        for case in sorted({r['case'] for r in w}):
            v=[r for r in w if r['case']==case]
            print(case,'net deph phase pool quad pilot',*[round(average(v,k),9) for k in ('net','deph','phase','pool','quad','pilot')])
        for n in truth.SIZES:
            v=[r for r in w if r['n']==n]
            print(n,'net vs pilot matched deph phase',*[study.interval(v,'net',k) for k in ('pilot','matched','deph','phase')])
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('net_results.json'));sys.exit()
    jobs=[(i,n,j) for i in range(len(trials.CASES)) for n in truth.SIZES for j in range(0,48 if i<6 else 32,4)]
    with ProcessPoolExecutor(8) as pool:rows=[r for group in pool.map(job,jobs) for r in group]
    report(rows)
    if '--save' in sys.argv:Path('net_results.json').write_text(json.dumps(rows,separators=(',',':')))
    else:
        for r,s in zip(rows,study.read('net_results.json'),strict=True):
            assert r['seed']==s['seed'] and max(abs(v-s['res'][k]) for k,v in r['res'].items())<2.e-9
