"""Fresh family-stratified test. Genotypes are fixed in amp_policy.json."""
import sys,json
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pairamp as pa, amp_tune as tune, study,trials,truth,overlap,turns,fast_control,all_mps,fourmps
from experiment import comp,average,H
BASE=3973265401
BUDGET=(64,1024,16384,262144)
@lru_cache(None)
def policy(n=0):return study.read('amp_policy.json')[str(n)]
@lru_cache(None)
def previous():return study.read('read_policy.json')['0']['net']
def tv(q,u):return float(abs(q-u).sum()/2)
def core(f,src,cfg):
    g=f.g
    C=overlap.Cuts(src[2],overlap.split(g.d,g.bits))
    return dict(deph=f.law(cfg['deph'],'deph'),matched=f.law(cfg['net'],'deph'),prod=f.law(cfg['prod'],'prod'),
        pilot=src[2],dual=turns.Features(g,src).build(1.).shrink(.35,.1),
        quad=overlap.positive(src[2]+.08**2*overlap.diag_phase2(C)),
        previous=pa.rd.encode(g,src).law(previous()),
        square=tune.classical(f,cfg['square'],True),direct=tune.classical(f,cfg['class']))
def job(r):
    g,src,f,W=tune.data(r);cfg=policy();alt=policy(r['n']);n=f.n;w=W.mean(0)
    p=lambda c:pa.full(*f.setting(c[0],c[1:]))[0]
    orig=p(cfg['net']);m=pa.moments(orig)[pa.xor(n)[0,1:]];x=m[:n]
    m0=pa.rd.join(x);q=core(f,src,cfg)
    q.update(net=f.from_prob(orig),ind=f.independent(x),diag=f.diag(m),diag0=f.diag(m0))
    q.update({k:f.law(cfg[k]) for k in ('shared','vacuum','noedge','exchange')})
    q['retuned_ind']=f.independent(pa.moments(p(cfg['ind']))[1<<np.arange(n)])
    q['retuned_diag']=f.diag(pa.moments(p(cfg['diag']))[pa.xor(n)[0,1:]])
    q['sizes_net']=f.law(alt['net']);q['sizes_deph']=f.law(alt['deph'],'deph')
    # Positive controls with identical quadratic term and the same singleton means.
    r0=f.R[0];u=m@f.R[1:];v=m0@f.R[1:]
    common=(q['net']+q['ind'])/2-r0*(u+v)
    q['lin']=pa.law(common+np.sqrt(2)*r0*u);q['lin0']=pa.law(common+np.sqrt(2)*r0*v)
    z=r0*(u-v);B=float(f.E.sum());M=float(np.sum((1-m*m)*f.E))
    info=dict(sites=n,active=int(sum(f.E[n:]>1.e-22)),nonzero=int(np.all(abs(r0)>1.e-15)),
        B=B,Bpair=float(f.E[n:].sum()),residual=M,signal=float(abs(z).sum()),
        remainder=tv(q['net']-2*z,q['ind']),netTV=tv(q['net'],q['ind']),netH=H(q['net'],q['ind']),
        diagTV=tv(q['net'],q['diag']),diagH=H(q['net'],q['diag']),maxcov=float(max(abs(m-m0))))
    assert abs(info['signal']-info['netTV'])<=B+1.e-11 and info['remainder']<=B+1.e-11 and info['diagTV']<=M+1.e-11
    assert max(abs(q['lin']-q['lin0']-np.sqrt(2)*z))<1.e-11
    assert max(abs(f.R.sum(0)**2-src[2]))<1.e-10 and max(abs(f.from_prob(pa.law_signs(x))-q['ind']))<1.e-11
    alpha,edges=f.circuit(cfg['net'])
    for chi in (4,8,16):
        G,d=fourmps.solve(alpha,edges,chi)
        key='mps'+str(chi);q[key]=f.decode(G)
        info[key]=H(q[key],q['net']);info['bound'+str(chi)]=min(1.,2*np.sqrt(B))*all_mps.hellinger_bound(d)
        assert info[key]<=info['bound'+str(chi)]+1.e-10
    q['diag8']=f.diag(fourmps.solve(alpha,edges,8)[0][0,1:])
    info['diag8H']=H(q['net'],q['diag8'])
    loss=lambda a:np.sqrt(np.maximum(0.,1.-np.sqrt(a)@w))
    res={k:float(loss(pa.law(v))) for k,v in q.items()}
    rng=np.random.default_rng(r['seed']+92345);dc=cfg['deph'];params=f.setting(dc[0],dc[1:])
    pd=pa.law_signs(pa.local(*params,'deph')[0])
    assert max(abs(q['deph']-f.from_prob(pd)))<1.e-10
    for budget in BUDGET:
        for k,pb in [('net',orig),('deph',pd)]:
            counts=rng.multinomial(budget,pb,size=12)
            res[k+str(budget)]=float(loss(f.batch(counts/budget)).mean())
    raw=lambda a:np.sqrt(np.maximum(0.,1.-W@np.sqrt(a)))
    integration={k:(raw(q['net'])-raw(q[k])).tolist() for k in ('ind','diag','deph','matched','previous','quad','dual')}
    return dict(r,res=res,info=info,integration=integration)
def report(rows):
    seeds={r['seed'] for r in rows};assert len(seeds)==len(rows)==768 and not seeds&set(study.read('amp_excluded.json'))
    for stress in (False,True):
        w=[r for r in rows if r['case'].startswith('sign')==stress]
        print('STRESS' if stress else 'ORDINARY',len(w),'H, net minus comparator, paired 95%, W/T/L, H²')
        for k in w[0]['res']:
            if k[-1].isdigit() and k.startswith(('net','deph')):continue
            print(k,'%.11f'%average(w,k),*comp(w,'net',k),'%.11f'%np.mean([r['res'][k]**2 for r in w]))
        for k,b in [('lin','lin0'),('diag','diag0'),('sizes_net','sizes_deph'),('sizes_net','quad')]:print(k,'minus',b,*comp(w,k,b))
        for s in BUDGET:
            a,b='net'+str(s),'deph'+str(s);print('shots',s,average(w,a),average(w,b),study.interval(w,a,b))
        for k in w[0]['info']:
            v=[r['info'][k] for r in w];print(k,'mean median max',np.mean(v),np.median(v),max(v))
        for k in w[0]['integration']:print('quad SE',k,np.std(np.mean([r['integration'][k] for r in w],0),ddof=1)/np.sqrt(8))
        for name in sorted({r['case'] for r in w}):
            v=[r for r in w if r['case']==name]
            print(name,'net ind deph matched previous quad dual',*[round(average(v,k),9) for k in ('net','ind','deph','matched','previous','quad','dual')])
        for n in truth.SIZES:
            v=[r for r in w if r['n']==n]
            print(n,'vs ind deph matched quad dual',*[study.interval(v,'net',k) for k in ('ind','deph','matched','quad','dual')])
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('amp_results.json'));sys.exit()
    jobs=[dict(case=trials.CASES[i][0],seed=BASE+i*1000000+n+251*j,n=n) for i in range(9) for n in truth.SIZES for j in range(48 if i<6 else 32)]
    with ProcessPoolExecutor(7) as pool:rows=list(pool.map(job,jobs,chunksize=2))
    report(rows)
    if '--save' in sys.argv:Path('amp_results.json').write_text(json.dumps(rows,separators=(',',':')))
    else:
        for r,s in zip(rows,study.read('amp_results.json'),strict=True):
            assert r['seed']==s['seed'] and max(abs(a-s['res'][k]) for k,a in r['res'].items())<2.e-9
