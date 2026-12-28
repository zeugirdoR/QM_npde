"""Paired trials. The fixed calibration file precedes evaluation on independent draws."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import sys,json
import numpy as np
import overlap as o,study,trials,truth,turns,rotations as old,fast_control
from experiment import average,comp
BASE=2358051011
RATES=(256,4096,65536)
@lru_cache(None)
def policy():return study.read('policy.json')
def tv(a,b):return float(.5*np.sum(abs(a-b)))
def fit_all(X,g):
    cfg=policy();src=turns.source(g,X);p=src[2]
    C=o.Cuts(p,o.split(g.d,g.bits))
    a,b=cfg['walk'];t=cfg['phase'];rev=o.ORDER[::-1]
    T=C.walk2();tab=C.word_table();P2=C.phase2();N2=o.diag_phase2(C)
    k=g.bits*(g.d//2);n=old.length(g.d)
    q=dict(walk=C.walk(a,b),phase=C.phase(t),gradient=p,selector=fast_control.fit(g,X),
        reverse=C.walk(a,b,rev),phase_rev=C.phase(t,rev),zero_phase=C.walk(a,0.),flip=C.walk(a,-b),
        matched=C.recorded(a),returned=C.recorded(cfg['returned']),matched_mix=o.mix(tab,a,b),mix=o.mix(tab,*cfg['mix']),
        full=o.mix(tab,np.pi/4,np.pi/4),phase_match=C.phase_noise(t),phase_noise=C.phase_noise(cfg['phase_noise']),
        phase2=o.positive(p+cfg['phase2']**2*P2),noise2=o.positive(p+cfg['noise2']**2*N2),small=o.w2(p,T,*cfg['small']),
        onewalk=old.direct(p,k,old.schedule(n,.075/np.sqrt(n),7*np.pi/16)),
        onesmall=old.small(p,k,n,.075/np.sqrt(n),-7*np.pi/16),onephase=old.Spectrum(p,k).phase(.12),
        dual=turns.Features(g,src).build(1.).shrink(.30,.20))
    for name,v in q.items():q[name]=o.clean(v)
    # Analyze the leading order-sensitive correction without outcome conditioning.
    pred=t*t*(P2-C.phase2(rev));obs=q['phase']-q['phase_rev']
    y=[C.H(i,C.x) for i in range(3)]
    comm=[C.H(i,y[j])-C.H(j,y[i]) for i,j in [(2,0),(2,1),(0,1)]]
    assert np.max(abs(pred-2*t*t*o.flat(C.x*sum(comm))))<1e-12
    info=dict(swap_order=tv(q['walk'],q['reverse']),phase_order=tv(q['phase'],q['phase_rev']),
        phase_order_error=tv(obs,pred),shift=tv(q['walk'],p),strict_shift=tv(q['phase'],p),
        comm=max(float(np.linalg.norm(x)) for x in comm),walk_small=tv(q['walk'],q['small']),
        phase_small=tv(q['phase'],q['phase2']),noise_small=tv(q['phase_noise'],q['noise2']),
        ret=tv(q['walk'],q['matched']),off=tv(q['phase'],q['phase_match']))
    return q,info
def job(params):
    i,n,j0=params;name,d,b=trials.CASES[i];g=o.many.Grid(d,b);rows=[]
    for j in range(j0,j0+4):
        seed=BASE+1000000*i+n+163*j
        X,W=trials.sample(name,g,n,seed)
        q,info=fit_all(X,g);w=W.mean(0)
        loss=lambda a:np.sqrt(np.maximum(0.,1.-np.sqrt(a)@w))
        res={k:float(loss(v)) for k,v in q.items()}
        qloss=lambda a:np.sqrt(np.maximum(0.,1.-W@np.sqrt(a)))
        quad={k:(qloss(q['walk'])-qloss(q[k])).tolist() for k in ('phase','returned','small','onewalk','phase_noise','dual')}
        rng=np.random.default_rng(seed+280178)
        for rate in RATES:
            count=rate*g.M
            for key in ('walk','phase','returned','phase_noise'):
                c=rng.multinomial(count,q[key],size=6)
                res[key+'_'+str(rate)]=float(loss(c/count).mean())
        rows.append(dict(case=name,n=n,seed=seed,res=res,info=info,quad=quad))
    return rows
def report(rows):
    seeds={r['seed'] for r in rows}
    assert len(rows)==len(seeds)==768 and not seeds&set(study.read('prior_seeds.json'))
    for stress in (False,True):
        w=[r for r in rows if r['case'].startswith('sign')==stress]
        print('\n','STRESS' if stress else 'ORDINARY',len(w),'H, walk - comparator, 95% paired CI, W/T/L, mean H2')
        for k in w[0]['res']:
            if k.split('_')[-1].isdigit():continue
            v,c=comp(w,'walk',k)
            print(k,'%.11f'%average(w,k),v,c,'%.10f'%np.mean([r['res'][k]**2 for r in w]))
        for k in ['phase_rev','phase_match','phase_noise','onephase','phase2','small','dual']:
            print('phase minus',k,*comp(w,'phase',k))
        print('noise minus noise2',*comp(w,'phase_noise','noise2'))
        for rate in RATES:
            names=[s+'_'+str(rate) for s in ('walk','phase','returned','phase_noise')]
            print('shot',rate,*[average(w,k) for k in names],'walk vs small',study.interval(w,names[0],'small'),'walk vs return',study.interval(w,names[0],names[2]))
        for k in w[0]['info']:
            z=np.array([r['info'][k] for r in w])
            print(k,'mean median max count>1e-12',z.mean(),np.median(z),max(z),sum(z>1e-12))
        for k in w[0]['quad']:
            print('quad SE',k,np.std(np.mean([r['quad'][k] for r in w],0),ddof=1)/np.sqrt(8))
        for case in sorted({r['case'] for r in w}):
            v=[r for r in w if r['case']==case]
            print(case,'walk phase ret small phase_noise dual',*[round(average(v,k),9) for k in ('walk','phase','returned','small','phase_noise','dual')])
        for n in truth.SIZES:
            v=[r for r in w if r['n']==n]
            print(n,'walk vs gradient ret small phase_noise',*[study.interval(v,'walk',k) for k in ('gradient','returned','small','phase_noise')])
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('results.json'));sys.exit()
    jobs=[(i,n,j) for i in range(len(trials.CASES)) for n in truth.SIZES for j in range(0,48 if i<6 else 32,4)]
    with ProcessPoolExecutor(8) as pool:rows=[r for group in pool.map(job,jobs) for r in group]
    report(rows)
    if '--save' in sys.argv:Path('results.json').write_text(json.dumps(rows,separators=(',',':')))
    else:
        for r,s in zip(rows,study.read('results.json'),strict=True):
            assert r['seed']==s['seed'] and max(abs(v-s['res'][k]) for k,v in r['res'].items())<2.e-9
