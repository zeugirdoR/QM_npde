"""Frozen controls on fresh paired samples. The oracle enters only in scoring."""
import sys,json
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import readable as rd,study,trials,truth,overlap,turns,fast_control,all_mps,excitation as past
from experiment import comp,average,H
BASE=3467498091
BUDGET=(64,1024,16384,262144)
@lru_cache(None)
def policy(n=0):return study.read('read_policy.json')[str(n)]
def tv(p,q):return float(.5*np.sum(abs(p-q)))
def shrink(f,c):
    u=(f.R[0]+np.linspace(*c,f.n)@f.R[1:])**2
    return u/u.sum()
def prob(x):
    p=np.array([1.])
    for v in x:p=np.r_[p*((1+v)/2),p*((1-v)/2)]
    return rd.nw.law(p)
def shot(f,p,budget,rng,reps=12):
    counts=rng.multinomial(budget,rd.nw.law(p),size=reps)
    m=np.stack([rd.moments(c/budget) for c in counts])
    return f.via_map(m)
def controls(g,src,f,cfg):
    C=overlap.Cuts(src[2],overlap.split(g.d,g.bits))
    return dict(deph=f.law(cfg['deph'],'deph'),prod=f.law(cfg['prod'],'prod'),shrink=shrink(f,cfg['shrink']),
                pilot=src[2],dual=turns.Features(g,src).build(1.).shrink(.35,.1),
                quad=overlap.positive(src[2]+.08**2*overlap.diag_phase2(C)))
def job(args):
    i,n,j=args;name,d,b=trials.CASES[i];g=rd.Grid(d,b)
    seed=BASE+i*1000000+n+191*j;X,W=trials.sample(name,g,n,seed)
    src=turns.source(g,X);f=rd.encode(g,src);cfg=policy();alt=policy(n)
    alpha,a,beta=f.setting(cfg['net']);edges=f.circuit(cfg['net'])[1]
    m,p=rd.dense(alpha,a,beta);m=m[0];x,XX=rd.unpack(m,f.n)
    q=controls(g,src,f,cfg)
    q.update(net=f.decode(m),single=f.independent(x),matched=f.law(cfg['net'],'deph'),
        factor=f.law(cfg['net'],'prod'),exchange=f.law(cfg['exchange']),create=f.law(cfg['create']),
        init=f.law(cfg['initial']),zero=f.independent(np.zeros(f.n)),input=f.independent(np.sin(2*alpha)),
        reverse=f.decode(rd.dense(alpha,a,beta,True)[0][0]),negative=f.decode(rd.dense(alpha,-a,beta)[0][0]),
        selector=fast_control.fit(g,X),previous=past.from_source(g,src)[0].law(('scale',2.,-.7)))
    for k,method in [('net','net'),('deph','deph'),('prod','prod'),('exchange','net')]:
        q['sep'+k]=f.law(alt[k],method)
    u=rd.dense(*f.setting(alt['single']))[0][0][:f.n]
    q['sepsingle']=f.independent(u)
    assert np.max(abs(f.measure(p)-q['net']))<1.e-10
    assert np.max(abs(f.R.sum(0)**2-src[2]))<1.e-10
    z=XX-np.outer(x,x);np.fill_diagonal(z,0.)
    info=dict(N=f.n,active=int(sum(f.energy>1e-18)),mass=float(f.energy.sum()),conn=float(np.max(abs(z))),
              rank=int(np.linalg.matrix_rank(f.map,tol=1e-10)),first=int(np.linalg.matrix_rank(f.map[:f.n],tol=1e-10)),
              capacity=f.n*(f.n+1)//2,separation=H(q['net'],q['single']))
    for k in ('matched','single','reverse','pilot','negative','factor'):info[k]=tv(q['net'],q[k])
    for chi in (2,4,8):
        v,C,dropped=all_mps.solve(alpha,edges,chi)
        key='mps'+str(chi);q[key]=f.decode(rd.join(v,C))
        info[key]=H(q[key],q['net']);info['bound'+str(chi)]=all_mps.hellinger_bound(dropped)
        assert info[key]<=info['bound'+str(chi)]+1e-11
    w=W.mean(0)
    loss=lambda u:np.sqrt(np.maximum(0.,1.-np.sqrt(u)@w))
    res={k:float(loss(rd.nw.law(v))) for k,v in q.items()}
    rng=np.random.default_rng(seed+151523);pd=prob(rd.singles(*f.setting(cfg['deph']),'deph')[0])
    assert max(abs(q['deph']-f.measure(pd)))<1e-11
    for budget in BUDGET:
        for k,law in [('net',p),('deph',pd)]:
            res[k+str(budget)]=float(loss(shot(f,law,budget,rng)).mean())
    raw=lambda q:np.sqrt(np.maximum(0.,1.-W@np.sqrt(q)))
    integration={k:(raw(q['net'])-raw(q[k])).tolist() for k in ('matched','deph','prod','single','quad','dual','previous')}
    return dict(case=name,n=n,seed=seed,res=res,info=info,integration=integration)
def report(rows):
    seeds={r['seed'] for r in rows}
    assert len(seeds)==len(rows)==768 and not seeds&set(study.read('read_excluded.json'))
    for stress in (False,True):
        w=[r for r in rows if r['case'].startswith('sign')==stress]
        print('STRESS' if stress else 'ORDINARY',len(w),'mean H, net - comparator, 95%, W/T/L, mean H²')
        for k in w[0]['res']:
            if k.startswith(('net','deph')) and k[-1].isdigit():continue
            print(k,'%.11f'%average(w,k),*comp(w,'net',k),'%.10f'%np.mean([r['res'][k]**2 for r in w]))
        for k in ('sepdeph','sepprod','sepsingle','sepexchange','quad','dual'):
            print('sepnet -',k,*comp(w,'sepnet',k))
        for r in BUDGET:
            a,b='net'+str(r),'deph'+str(r)
            print('shots',r,average(w,a),average(w,b),study.interval(w,a,b))
        for k in w[0]['info']:
            v=[r['info'][k] for r in w]
            print(k,'mean median max',np.mean(v),np.median(v),max(v))
        for k in w[0]['integration']:print('quad SE',k,np.std(np.mean([r['integration'][k] for r in w],0),ddof=1)/np.sqrt(8))
        for name in sorted({r['case'] for r in w}):
            v=[r for r in w if r['case']==name]
            print(name,'rank first,all,cap',*[np.median([r['info'][k] for r in v]) for k in ('first','rank','capacity')],'net single deph quad dual',*[round(average(v,k),9) for k in ('net','single','deph','quad','dual')])
        for n in truth.SIZES:
            v=[r for r in w if r['n']==n]
            print(n,'vs single deph prod quad',*[study.interval(v,'net',k) for k in ('single','deph','prod','quad')])
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('read_results.json'));sys.exit()
    jobs=[(i,n,j) for i in range(9) for n in truth.SIZES for j in range(48 if i<6 else 32)]
    with ProcessPoolExecutor(7) as pool:rows=list(pool.map(job,jobs,chunksize=2))
    report(rows)
    if '--save' in sys.argv:Path('read_results.json').write_text(json.dumps(rows,separators=(',',':')))
    else:
        for r,v in zip(rows,study.read('read_results.json'),strict=True):
            assert r['seed']==v['seed'] and max(abs(a-v['res'][k]) for k,a in r['res'].items())<2.e-9
