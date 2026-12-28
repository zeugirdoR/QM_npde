"""Independent paired evaluation. Truth only enters scoring."""
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,sys
import numpy as np
import excitation as ex, network as nw, turns, model, overlap, trials, truth, study, fast_control, pair_scale, pair_mps
from experiment import average,comp,H
BASE=3141267301
RATES=(16,256,4096,65536)
@lru_cache(None)
def policy(n=0):return study.read('pair_policy.json')[str(n)]
def tv(p,q):return float(.5*np.abs(p-q).sum())
def job(args):
    i,n,j=args;name,d,b=trials.CASES[i];g=ex.Grid(d,b)
    seed=BASE+1000000*i+n+193*j;X,W=trials.sample(name,g,n,seed)
    src=turns.source(g,X);p=src[2];fit,bank,P=ex.from_source(g,src);alpha=fit.alpha
    f=lambda v:ex.decode(fit.basis,v)
    cfg=policy();sep=policy(n);a,beta=ex.schedule(alpha,cfg['net'])
    out,v=ex.exact(alpha,a,beta);x=out[0];q={'net':f(x)}
    assert np.max(abs(f(ex.classical(alpha,1.,0.))-p))<1.e-11
    for k,method in [('deph','dephased'),('prod','product'),('exchange','coherent'),('create','coherent'),('plain','classical'),('ray','classical')]:
        q[k]=fit.law(cfg[k],method)
    for k,method in [('net','coherent'),('deph','dephased'),('prod','product'),('exchange','coherent'),('plain','classical')]:
        q['sep'+k]=fit.law(sep[k],method)
    q['pinch']=f(ex.single_local(alpha,*ex.schedule(alpha,cfg['pinch']),True)*[0.,1.])
    q['matched']=fit.law(cfg['net'],'dephased');q['factor']=fit.law(cfg['net'],'product')
    q['no_create']=f(ex.exact(alpha,0.,beta)[0][0])
    q['negative']=f(ex.exact(alpha,-a,beta)[0][0])
    q['reverse']=f(ex.exact(alpha,a,beta,True)[0][0])
    q['pilot']=p;q['center']=fit.basis[0]**2
    q['dual']=P.shrink(.35,.10);q['star']=bank.coherent(.65,.35)
    C=overlap.Cuts(p,overlap.split(g.d,g.bits))
    q['quad']=overlap.positive(p+.08**2*overlap.diag_phase2(C))
    q['selector']=fast_control.fit(g,X)
    # Strong nonuniform pulses, same initial data and exactly the same decoder.
    strong=pair_scale.parameters(len(alpha))[1];s=pair_scale.evolve(alpha,strong)
    q['strong']=f(ex.marginal(s));q['strong_deph']=f(pair_scale.dephase(alpha,strong))
    # Exact and compressed-state audits.
    init=pair_scale.occupations(pair_scale.initial(alpha))
    prob=pair_scale.occupations(v);pb=pair_scale.occupations(s)
    h=np.arange(len(prob));info=dict(N=len(alpha),angle=a,beta=beta,
        mean0=float(h@init),mean=float(h@prob),meanstrong=float(h@pb),
        tail0=float(init[3:].sum()),tail=float(prob[3:].sum()),tailstrong=float(pb[3:].sum()),
        parity=float(abs(init[::2].sum()-prob[::2].sum())),mixed=float((1.-np.linalg.norm(x))*.5))
    edges=ex.edges(alpha,cfg['net'])
    for chi in [2,4,8]:
        y,z=pair_mps.solve(alpha,edges,chi)
        q['mps'+str(chi)]=f(y)
        info['td'+str(chi)]=float(.5*np.linalg.norm(x-y))
        info['h'+str(chi)]=H(q['net'],q['mps'+str(chi)])
        info['bd'+str(chi)]=float(min(1.,np.sqrt(z).sum()))
        assert info['td'+str(chi)]<=info['bd'+str(chi)]+1e-10
    for k in ('negative','reverse','matched','factor','prod','no_create','exchange','pilot'):
        info[k]=tv(q['net'],q[k])
    w=W.mean(0)
    def loss(q):return np.sqrt(np.maximum(0.,1.-np.sqrt(q)@w))
    res={k:float(loss(nw.law(u))) for k,u in q.items()}
    rng=np.random.default_rng(seed+45218)
    for rate in RATES:
        count=rate*g.M
        for k in ('net','deph','matched'):
            z=rng.multinomial(count,nw.law(q[k]),size=6)
            res[k+'_'+str(rate)]=float(loss(z/count).mean())
    raw=lambda u:np.sqrt(np.maximum(0.,1.-W@np.sqrt(u)))
    quad={k:(raw(q['net'])-raw(q[k])).tolist() for k in ('deph','prod','factor','exchange','quad','dual','mps4')}
    return dict(case=name,seed=seed,n=n,res=res,info=info,quad=quad)
def report(rows):
    seeds={r['seed'] for r in rows}
    assert len(rows)==len(seeds)==768 and not seeds&set(study.read('past_seeds.json'))
    for stress in (False,True):
        w=[r for r in rows if r['case'].startswith('sign')==stress]
        print('STRESS' if stress else 'ORDINARY',len(w),'mean H, net - other, nominal 95%, W/T/L, mean H²')
        for k in w[0]['res']:
            if k.split('_')[-1].isdigit():continue
            print(k,'%.11f'%average(w,k),*comp(w,'net',k),'%.10f'%np.mean([r['res'][k]**2 for r in w]))
        for k in ('sepdeph','sepprod','sepexchange','sepplain','quad','dual'):
            print('sepnet -',k,*comp(w,'sepnet',k))
        for rate in RATES:
            names=[z+'_'+str(rate) for z in ('net','deph','matched')]
            print('shots per cell',rate,*[average(w,k) for k in names],study.interval(w,names[0],names[1]))
        for k in w[0]['info']:
            a=np.array([r['info'][k] for r in w])
            print('metric',k,'avg/median/max',a.mean(),np.median(a),max(a))
        for k in w[0]['quad']:
            print('quad SE',k,np.std(np.mean([r['quad'][k] for r in w],0),ddof=1)/np.sqrt(8))
        for name in sorted({r['case'] for r in w}):
            v=[r for r in w if r['case']==name]
            print(name,'net matched deph prod exchange quad dual',*[round(average(v,k),9) for k in ('net','matched','deph','prod','exchange','quad','dual')])
        for n in truth.SIZES:
            v=[r for r in w if r['n']==n]
            print(n,'net - deph prod exchange quad',*[study.interval(v,'net',k) for k in ('deph','prod','exchange','quad')])
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('pair_results.json'));sys.exit()
    jobs=[(i,n,j) for i in range(9) for n in truth.SIZES for j in range(48 if i<6 else 32)]
    with ProcessPoolExecutor(7) as pool:rows=list(pool.map(job,jobs,chunksize=2))
    report(rows)
    if '--save' in sys.argv:Path('pair_results.json').write_text(json.dumps(rows,separators=(',',':')))
    else:
        for r,v in zip(rows,study.read('pair_results.json'),strict=True):
            assert r['seed']==v['seed'] and max(abs(a-v['res'][k]) for k,a in r['res'].items())<2.e-9
