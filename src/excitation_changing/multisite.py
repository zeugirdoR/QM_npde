"""Several statistical thresholds per coordinate. More logical sites than address bits."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np,json,sys,time
import pair_mps,pair_test as ev,excitation as ex,network as nw,study,trials,truth,turns,overlap
from experiment import comp,average,H
BASE=3389812037
def encode(g,src):
    r=(g.d+1)//2
    levels=[1.] if r==1 else np.geomspace(.5,2.,r)
    feats=turns.Features(g,src);xs=[np.sqrt(src[2])[None,:]]
    for level in levels:
        P=feats.build(level);Z=nw.directions(g,P)
        if g.bits==1:Z=Z[::2]
        xs.append(nw.normalize(P.s-Z))
    return ex.encode(g,np.vstack(xs))
def job(job):
    i,n,j=job;name,d,b=trials.CASES[i];g=ex.Grid(d,b)
    seed=BASE+1000000*i+n+173*j;cfg=ev.policy()
    X,W=trials.sample(name,g,n,seed);w=W.mean(0)
    tic=time.perf_counter();src=turns.source(g,X)
    f=encode(g,src);N=len(f.alpha);edges=ex.edges(f.alpha,cfg['net'])
    fitms=1e3*(time.perf_counter()-tic)
    h=lambda q:float(np.sqrt(max(0.,1-np.sqrt(q)@w)))
    dec=lambda y:ex.decode(f.basis,y)
    q={'deph':f.law(cfg['deph'],'dephased'),'matched':f.law(cfg['net'],'dephased'),
        'prod':f.law(cfg['prod'],'product'),'plain':f.law(cfg['plain'],'classical'),
        'dual':turns.Features(g,src).build(1.).shrink(.35,.1)}
    C=overlap.Cuts(src[2],overlap.split(g.d,g.bits))
    q['quad']=overlap.positive(src[2]+.08**2*overlap.diag_phase2(C))
    info={'sites':N,'pulses':len(edges),'fit_ms':fitms}
    for chi in (8,24):
        tic=time.perf_counter();xz,p=pair_mps.solve(f.alpha,edges,chi)
        q['mps'+str(chi)]=dec(xz)
        info['ms'+str(chi)]=1e3*(time.perf_counter()-tic)
        # H <= sum of pure-state distances between consecutive normalized approximations.
        # p is discarded Schmidt weight immediately before each renormalization.
        p=np.clip(p,0.,1.)
        info['bound'+str(chi)]=float(min(1.,np.sum(np.sqrt(p/(1.+np.sqrt(1.-p))))))
    info['difference']=H(q['mps8'],q['mps24'])
    if N<=17:
        q['net']=f.law(cfg['net'])
        assert H(q['net'],q['mps24'])<info['bound24']+1.e-10
        info['bound']=0.;info['actual']=H(q['net'],q['mps24'])
    else:
        q['net']=q['mps24'];info['bound']=info['bound24']
    return dict(case=name,n=n,seed=seed,info=info,res={k:h(y) for k,y in q.items()})
def report(rows):
    seeds={r['seed'] for r in rows}
    assert len(seeds)==len(rows)==192 and not seeds&({r['seed'] for r in study.read('pair_results.json')}|set(study.read('past_seeds.json')))
    for stress in [False,True]:
        w=[r for r in rows if r['case'].startswith('sign')==stress]
        print('STRESS' if stress else 'ORDINARY',len(w),'mean bound',np.mean([r['info']['bound'] for r in w]))
        for k in w[0]['res']:print(k,average(w,k),study.interval(w,'net',k))
        for N in sorted({r['info']['sites'] for r in w}):
            z=[r for r in w if r['info']['sites']==N]
            print('N',N,len(z),'H net,deph,prod,quad,dual',*[round(average(z,k),9) for k in ('net','deph','prod','quad','dual')])
            print('mean: difference,bound8,bound24,maxbound24,ms24',*[float(np.mean([r['info'][k] for r in z])) for k in ('difference','bound8','bound24')],max(r['info']['bound24'] for r in z),np.median([r['info']['ms24'] for r in z]))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('multi_results.json'));sys.exit()
    jobs=[(i,n,j) for i in range(9) for n in truth.SIZES for j in range(12 if i<6 else 8)]
    with ProcessPoolExecutor(6) as pool:rows=list(pool.map(job,jobs))
    report(rows)
    if '--save' in sys.argv:Path('multi_results.json').write_text(json.dumps(rows,separators=(',',':')))
    else:
        for r,s in zip(rows,study.read('multi_results.json'),strict=True):
            assert r['seed']==s['seed'] and max(abs(a-s['res'][k]) for k,a in r['res'].items())<1.e-8
