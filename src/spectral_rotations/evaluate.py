"""Held-out comparisons on ordinary and sign families. All tuning uses older draws."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,sys
from functools import lru_cache
import numpy as np
import many,turns,truth,study,rotations as rot,train_spin as train,trials,rewrite,cubic,experiment,fast_control,hierarchy as hh
from experiment import comp,average
BASE=2185129331
RATES=(256,4096,65536)
@lru_cache(None)
def config():return {**study.read('spin_config.json'),**study.read('return_config.json')}
@lru_cache(None)
def prior():return study.read('choice.json')
def estimate(X,g):
    settings=config();d=g.d;k=g.bits*(d//2);n=rot.length(d)
    src=turns.source(g,X);p=src[2];R=rot.Spectrum(p,k);l=R.lam
    seq=train.sequence(d,settings['walk']);a=seq[0][1];b=seq[1][1]
    x,h,dev=rot.sectors(l,seq,True);walk=R.read(x,h)
    direct=rot.direct(p,k,seq)
    t=settings['phase'];phase=R.phase(t)
    v,j=settings['hybrid'];w,t2=settings['relaxed']
    Xc=R.F(np.exp(-1j*t*l))
    errsv=float(abs(np.linalg.svd(Xc,compute_uv=False)-np.linalg.svd(R.X,compute_uv=False)).max())
    marg=lambda q:q.reshape(-1,1<<k)
    diff=lambda q:abs(marg(q).sum(1)-marg(p).sum(1)).max()
    devp=max(diff(phase),abs(marg(phase).sum(0)-marg(p).sum(0)).max())
    table=R.table(n)
    mix=train.sequence(d,settings['mix'])
    ret=train.sequence(d,(settings['return'],b))
    q=dict(walk=walk,phase=phase,gradient=p,selector=fast_control.fit(g,X),
        flip=R.walk(rot.schedule(n,a,-b)),mix=rot.words(mix,'mix')@table,matched=rot.words(seq,'mix')@table,
        pinch=rot.words(seq,'all')@table,returned=R.deph(ret,'return'),matched_return=R.deph(seq,'return'),
        strict_pinched=R.strict_record(t),strict_tuned=R.strict_record(settings['pinch']),
        partial=R.strict_record(t2,w),schmidt=R.schmidt_deph(),product=(1-settings['product'])*p+settings['product']*R.M,
        phase2=R.phase2(settings['phase2']**2),hybrid=(1-v)*R.phase(j)+v*R.M,
        small=rot.small(p,k,n,settings['small'][0]/np.sqrt(n),settings['small'][1]),
        dual=turns.Features(g,src).build(1.).shrink(.30,.20),
        cubic=cubic.approx(rewrite.fit_source(g,src),*experiment.angles('coherent',d,prior())),
        cycle=hh.law(p,k,n,.25,-1),oldhybrid=hh.classical(p,k,n,-.0075,.0035))
    for key,y in q.items():
        assert y.min()>-1.e-12 and abs(y.sum()-1)<2.e-10
        q[key]=rot.check(y)
    tv=lambda a,b:float(.5*abs(a-b).sum())
    info=dict(sector=dev,sv=errsv,phase_marginal=devp,walk_B=diff(walk),direct=float(abs(direct-walk).max()),
        outside=float(np.sum(l*(1.-l*l)*abs(h)**2)),
        shift=tv(walk,p),phase_shift=tv(phase,p),sign=tv(walk,q['flip']),
        TVsmall=tv(walk,q['small']),TVphase2=tv(phase,q['phase2']),TVrecord=tv(walk,q['matched_return']))
    assert max(info[key] for key in ('sector','sv','phase_marginal','walk_B','direct'))<1e-11
    return q,info
def job(task):
    i,n,offset=task;name,d,b=trials.CASES[i];g=many.Grid(d,b)
    out=[]
    for j in range(offset,offset+4):
        seed=BASE+i*1_000_000+n+j*163
        X,W=trials.sample(name,g,n,seed)
        q,info=estimate(X,g);w=W.mean(0)
        loss=lambda v:np.sqrt(np.maximum(0.,1.-np.sqrt(v)@w))
        res={key:float(loss(y)) for key,y in q.items()}
        qr=lambda y:np.sqrt(np.maximum(0.,1.-W@np.sqrt(y)))
        quad={key:(qr(q['walk'])-qr(q[key])).tolist() for key in ('phase','returned','mix','small','oldhybrid','dual')}
        rng=np.random.default_rng(seed+53579)
        for rate in RATES:
            L=rate*g.M
            for key in ('walk','phase','returned','mix'):
                counts=rng.multinomial(L,q[key],size=6)
                res[key+'_'+str(rate)]=float(loss(counts/L).mean())
        out.append(dict(case=name,n=n,seed=seed,res=res,info=info,quad=quad))
    return out
def report(rows):
    assert len(rows)==768==len({r['seed'] for r in rows})
    for path in ('development.json','old_seeds.json'):
        assert not {r['seed'] for r in rows}&{r['seed'] for r in study.read(path)}
    for stress in [False,True]:
        y=[r for r in rows if r['case'].startswith('sign')==stress]
        print('\n','STRESS' if stress else 'STANDARD',len(y),'mean H, walk minus comparator [nominal paired 95%], W/T/L, mean H squared')
        for k in y[0]['res']:
            if k.split('_')[-1].isdigit():continue
            iv,c=comp(y,'walk',k)
            print(k,'%.11f'%average(y,k),iv,c,'%.11f'%np.mean([r['res'][k]**2 for r in y]))
        for k in ('gradient','strict_pinched','partial','phase2','hybrid','oldhybrid','dual','mix','returned','small'):
            print('phase minus',k,*comp(y,'phase',k))
        for v in RATES:
            c='walk_'+str(v);p='phase_'+str(v);r='returned_'+str(v);m='mix_'+str(v)
            print('shot',v,*[average(y,k) for k in (c,p,r,m)],'walk vs small',study.interval(y,c,'small'),'walk vs return',study.interval(y,c,r))
        for k in y[0]['info']:
            a=[r['info'][k] for r in y]
            print(k,'mean median max',np.mean(a),np.median(a),max(a))
        for k in y[0]['quad']:
            print('quadrature SE',k,np.std(np.mean([r['quad'][k] for r in y],0),ddof=1)/np.sqrt(8))
        for name in sorted({r['case'] for r in y}):
            z=[r for r in y if r['case']==name]
            print(name,'walk,phase,ret,mix,small,oldhybrid,dual',*[round(average(z,k),9) for k in ('walk','phase','returned','mix','small','oldhybrid','dual')])
        for n in truth.SIZES:
            z=[r for r in y if r['n']==n]
            print(n,'vs grad,ret,small,oldhybrid',*[study.interval(z,'walk',k) for k in ('gradient','returned','small','oldhybrid')])
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('spin_results.json'));sys.exit()
    jobs=[(i,n,start) for i in range(len(trials.CASES)) for n in truth.SIZES for start in range(0,48 if i<6 else 32,4)]
    with ProcessPoolExecutor(8) as pool:rows=[r for part in pool.map(job,jobs) for r in part]
    report(rows)
    if '--save' in sys.argv:Path('spin_results.json').write_text(json.dumps(rows,separators=(',',':')))
    else:
        for r,s in zip(rows,study.read('spin_results.json'),strict=True):
            assert r['seed']==s['seed'] and max(abs(v-s['res'][k]) for k,v in r['res'].items())<2.e-9
