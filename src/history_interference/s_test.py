"""Independent test sets, exact density laws and ideal finite shots."""
import sys,json
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import signed as s, study, trials, truth, turns,overlap,fast_control,s_tangent, pairamp as pa
from experiment import comp,average,H
BASE=4427341911
BUDGET=(64,1024,16384,262144)
@lru_cache(None)
def policy(n=0):return study.read('s_policy.json')[str(n)]
@lru_cache(None)
def prior():return study.read('amp_policy.json')['0']['net']
def bound(n,drop):
    # Discarded branches remain orthogonal to the final branch within each single sweep.
    sizes=[*range(n-2,0,-1),n-1];assert sum(sizes)==len(drop)
    sums=np.add.reduceat(np.log1p(-np.asarray(drop)),np.r_[0,np.cumsum(sizes)[:-1]])
    return min(1.,float(np.sqrt(-np.expm1(.5*sums)).sum()))
def controls(g,X):
    src=turns.source(g,X);C=overlap.Cuts(src[2],overlap.split(g.d,g.bits))
    return dict(full=src[2],quad=overlap.positive(src[2]+.08**2*overlap.diag_phase2(C)),
         dual=turns.Features(g,src).build(1.).shrink(.35,.1),fast=fast_control.fit(g,X),
         previous=pa.encode(g,src).law(prior()))
def unit(v,w,rng,alt):
    f=v.f;n=f.n;cfg=policy();p=cfg['net'];x=p[0]
    q0,D,J,G=v.geom(x);a=s.rotation(n,J,G,v.m,p[1:])[0];d=a@D
    q=dict(null=q0,root_match=s.classical(q0,D,a),tan_match=f.decode(s_tangent.gram(n,a,x)),pilot=f.R.sum(0)**2)
    signs=np.stack([a,-a,abs(a),a*rng.choice([-1.,1.],len(a))])
    exact=s.dense(n,signs,x);q.update(zip(('net','reverse','unsigned','random'),f.batch(exact)))
    q['matched']=f.from_prob(s.dense(n,a,x,True)[0])
    dp=cfg['deph'];b=v.params(dp)[2];pd=s.dense(n,b,dp[0],True)[0]
    q['deph']=f.from_prob(pd);q['root']=v.law(cfg['root'],'class')
    q['tangent']=v.law(cfg['tangent'],'tangent')
    for k in ('empirical','smoothed','local','vacuum','zero'):q[k]=v.law(cfg[k])
    q['size_net']=v.law(alt['net']);q['size_deph']=v.law(alt['deph'],'deph')
    # Truth used only below for evaluation. w is the integrated root of the continuous population.
    den=np.sqrt(q0);gtrue=2*(D@np.divide(w-den,den,out=np.zeros_like(w),where=den>0))
    g=G[int(p[1])];est=float(g@a);pop=float(gtrue@a)
    assert est>=-1.e-12
    norm=np.linalg.norm(a)
    h=1.e-5
    fd=f.batch(s.dense(n,np.stack((h*a,-h*a)),x))
    err=float(max(abs((fd[0]-fd[1])/(2*h)-d)));assert err<1.e-8
    fdI=float((np.sqrt(fd[0])-np.sqrt(fd[1]))@np.sqrt(v.emp)*2/h)
    assert abs(fdI-est)<1.e-7
    val=float(4*((np.sqrt(q['net'])-den)@np.sqrt(v.emp)))
    gain=float(4*((np.sqrt(q['net'])-den)@w))
    info=dict(est=est,truth=pop,empirical_gain=val,true_gain=gain,grad_error=err,grad_I=abs(est-fdI),
        norm=float(norm),largest=float(np.max(abs(a))),numneg=int(sum(a< -1e-10)),numpos=int(sum(a>1e-10)),B=float(f.E.sum()),
        tv=float(abs(q['net']-q['matched']).sum()/2))
    for chi in (4,8,16):
        C,drop=s.mps(n,a,x,chi);k='mps'+str(chi);q[k]=f.decode(C)
        info['bound'+str(chi)]=min(1.,2*np.sqrt(info['B']))*bound(n,drop)
        assert H(q[k],q['net'])<=info['bound'+str(chi)]+1.e-10
    for total in BUDGET:
        for k,law in [('net',exact[0]),('deph',pd)]:
            q[k+str(total)]=f.batch(rng.multinomial(total//2,law,size=12)/(total//2))
    return q,info
def job(r):
    g,X,W,folds=s.data(r);w=W.mean(0);rng=np.random.default_rng(r['seed']+152731)
    parts,info=zip(*(unit(v,w,rng,policy(r['n'])) for v in folds))
    q={k:(parts[0][k]+parts[1][k])*.5 for k in parts[0]}
    q.update(controls(g,X))
    loss=lambda v:np.sqrt(np.maximum(0.,1.-np.sqrt(v)@w))
    res={k:float(np.mean(loss(pa.law(v)))) for k,v in q.items()}
    sep={k:H(q['net'],q[k]) for k in ('tan_match','root_match','matched','null','mps4','mps8','mps16')}
    raw=lambda p:np.sqrt(np.maximum(0.,1.-W@np.sqrt(p)))
    num={k:(raw(q['net'])-raw(q[k])).tolist() for k in ('deph','matched','root','tan_match','quad','null')}
    return dict(r,res=res,sep=sep,info=info,integration=num)
def report(rows):
    seeds={r['seed'] for r in rows};assert len(seeds)==len(rows)==768 and not seeds&set(study.read('s_excluded.json'))
    for stress in (False,True):
        w=[r for r in rows if r['case'].startswith('sign')==stress]
        print('STRESS' if stress else 'ORDINARY',len(w),'H, net minus other, 95%, W/T/L, H²')
        for k in w[0]['res']:
            if k[-1].isdigit() and k.startswith(('net','deph')):continue
            print(k,'%.11f'%average(w,k),*comp(w,'net',k),'%.11f'%np.mean([r['res'][k]**2 for r in w]))
        print('by size tuning vs deph',*comp(w,'size_net','size_deph'))
        for t in BUDGET:
            a,b='net'+str(t),'deph'+str(t);print('shots',t,average(w,a),average(w,b),study.interval(w,a,b))
        for k in w[0]['sep']:
            v=[r['sep'][k] for r in w];print('H gap',k,np.mean(v),np.median(v),max(v))
        for k in w[0]['info'][0]:
            v=np.array([u[k] for r in w for u in r['info']]);print('split',k,np.mean(v),np.median(v),max(v),sum(v>1.e-12),sum(v< -1.e-12))
        for k in w[0]['integration']:print('quadrature SE',k,np.std(np.mean([r['integration'][k] for r in w],0),ddof=1)/np.sqrt(8))
        for name in sorted({r['case'] for r in w}):
            v=[r for r in w if r['case']==name]
            print(name,'net matched deph root tangent quad dual',*[round(average(v,k),9) for k in ('net','matched','deph','root','tangent','quad','dual')])
        for n in truth.SIZES:
            v=[r for r in w if r['n']==n]
            print(n,'vs matched deph root tan quad dual',*[study.interval(v,'net',k) for k in ('matched','deph','root','tan_match','quad','dual')])
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('s_results.json'));sys.exit()
    jobs=[dict(case=trials.CASES[i][0],seed=BASE+i*1000000+n+229*j,n=n) for i in range(9) for n in truth.SIZES for j in range(48 if i<6 else 32)]
    with ProcessPoolExecutor(7) as pool:rows=list(pool.map(job,jobs,chunksize=3))
    report(rows)
    if '--save' in sys.argv:Path('s_results.json').write_text(json.dumps(rows,separators=(',',':')))
    else:
        for r,v in zip(rows,study.read('s_results.json'),strict=True):
            assert r['seed']==v['seed'] and max(abs(a-v['res'][k]) for k,a in r['res'].items())<2.e-9
