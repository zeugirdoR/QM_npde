"""Frozen-policy evaluation on fresh continuous and sign-interaction data."""
from concurrent.futures import ProcessPoolExecutor
import sys,json
from pathlib import Path
from functools import lru_cache
import numpy as np
import dynamic as dy,twopop as tp,recombine as rc,study,signed as sg,s_test,trials,truth,memory as hm
from experiment import average,comp
BASE=11572149438
SHOTS=(1024,16384,262144,1048576,16777216)
@lru_cache(None)
def policy():return study.read('hm_policy.json')
def unit(v,truthw,rng,shots=True):
    cfg=policy();ax=tp.axis(v,.93);b=tp.target(v,0);r=ax.r;F=dy.Frame(r)
    times=sorted({1.55,*[p[0] for p in cfg.values()]});V,S=dy.seed(ax,b,times)
    def state(p):return V[times.index(p[0])],S[times.index(p[0])]
    def old(p):return {k:y[0] for k,y in rc.laws(F,*state(p),p[1:],extra=False).items()}
    p=cfg['net'];t,beta,delta,gamma,eta=p
    u,s=state(p);X=hm.Data(F,u,s);a=X.a;w=X.w
    C=hm.compiled(F.m,*p[1:]);q=C.laws(X,True)
    q['filter'],bound=hm.fast_filter(X,p[1:],True)
    off=old(p);q['matched_deph']=off['deph'];q['matched_off']=off['net']
    for k in ('deph','off','scalar'):q[k]=old(cfg[k])['net' if k=='off' else k]
    if shots:
        for tag,ap in [('old',[1.55,.35,1.2,-.075,1.7]),('broad',[1.55,np.pi/4,.17,np.pi/4,-.23]),('flat',[1.55,np.pi/4,0.,np.pi/4,0.])]:
            aux=hm.Data(F,*state(ap));oi=old(ap)
            q[tag]=hm.compiled(F.m,*ap[1:]).laws(aux)['net']
            q[tag+'_off']=oi['net'];q[tag+'_deph']=oi['deph']
    old_v,old_s=state([1.55])
    q['old_damp']=(old_v@old_v)*r*r+old_s**2+2*(r@b)*np.cos(.55)**3*r*old_s
    q['zero']=r*r;q['root']=tp.classical(ax,b,.01,.5)
    if shots:
        for n in SHOTS:
            for k in ('net','matched_deph','deph'):
                q[k+str(n)]=rng.multinomial(n//2,q[k],size=8)/(n//2)
    tv=lambda k:float(.5*abs(q['net']-q[k]).sum())
    assert tv('filter')<=bound+1e-10
    np.testing.assert_allclose(C.Z[:,0],hm.signature(F.m,*p[1:]),atol=1e-11)
    gain=lambda ref,k:float(4*(np.sqrt(q['net'])-np.sqrt(q[k]))@ref)
    z=C.Z[:,0];m=s@s;mean_z=float((w*w)@z/m) if m>1.e-22 else 0.
    info=dict(E=len(ax.U),mass=m,tv_deph=tv('matched_deph'),tv_off=tv('matched_off'),tv_reference=tv('reference'),
        tv_nonzero=tv('return_only'),tv_surrogate=tv('surrogate'),tv_filter=tv('filter'),bound=float(bound),
        filter_mean=mean_z,training=gain(b,'zero'),population=gain(truthw,'zero'),
        memory_train=gain(b,'matched_off'),memory_true=gain(truthw,'matched_off'))
    return q,info
def job(row):
    g,X,W,folds=sg.data(row);w=W.mean(0);rng=np.random.default_rng(row['seed']+391061)
    parts,info=zip(*(unit(v,w,rng) for v in folds))
    q={k:(parts[0][k]+parts[1][k])*.5 for k in parts[0]}
    q.update(s_test.controls(g,X))
    loss=lambda v:np.sqrt(np.maximum(0.,1.-np.sqrt(v)@w))
    res={k:float(np.mean(loss(tp.normalize(v)))) for k,v in q.items()}
    raw=lambda p:np.sqrt(np.maximum(0.,1.-W@np.sqrt(p)))
    num={k:(raw(q['net'])-raw(q[k])).tolist() for k in ('matched_deph','deph','matched_off','filter','surrogate','scalar','dual')}
    return dict(row,res=res,info=info,integration=num)
def report(rows):
    seeds={r['seed'] for r in rows}
    assert len(seeds)==len(rows)==768 and not seeds&set(study.read('hm_excluded.json'))
    for stress in (False,True):
        w=[r for r in rows if r['case'].startswith('sign')==stress]
        print('STRESS' if stress else 'ORDINARY',len(w),'mean H, net minus other, 95%, W/T/L')
        for k in w[0]['res']:
            if k[-1].isdigit():continue
            print(k,'%.11f'%average(w,k),*comp(w,'net',k))
        for k in ('old','broad','flat'):
            for comparator in ('_off','_deph'):print('effect',k,comparator,*comp(w,k,k+comparator))
        for n in SHOTS:
            a,b,c=[k+str(n) for k in ('net','matched_deph','deph')]
            print('shots',n,average(w,a),average(w,b),average(w,c),study.interval(w,a,b),study.interval(w,a,c))
        for k in w[0]['info'][0]:
            v=np.array([u[k] for r in w for u in r['info']]);print('split',k,np.mean(v),np.median(v),max(v),sum(v>1.e-12),sum(v< -1.e-12))
        for k in w[0]['integration']:print('quadrature SE',k,np.std(np.mean([r['integration'][k] for r in w],0),ddof=1)/np.sqrt(8))
        for name in sorted({r['case'] for r in w}):
            v=[r for r in w if r['case']==name]
            print(name,'net matched_deph deph filter matched_off dual',*[round(average(v,k),10) for k in ('net','matched_deph','deph','filter','matched_off','dual')])
        for n in truth.SIZES:
            v=[r for r in w if r['n']==n]
            print(n,'vs matched deph, tuned deph, filter, matched off, dual',*[study.interval(v,'net',k) for k in ('matched_deph','deph','filter','matched_off','dual')])
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('hm_results.json'));sys.exit()
    jobs=[dict(case=trials.CASES[i][0],seed=BASE+i*1000000+n+491*j,n=n) for i in range(9) for n in truth.SIZES for j in range(48 if i<6 else 32)]
    with ProcessPoolExecutor(8) as pool:rows=list(pool.map(job,jobs,chunksize=2))
    report(rows)
    if '--save' in sys.argv:Path('hm_results.json').write_text(json.dumps(rows,separators=(',',':')))
    else:
        for r,v in zip(rows,study.read('hm_results.json'),strict=True):
            assert r['seed']==v['seed'] and max(abs(a-v['res'][k]) for k,a in r['res'].items())<2.e-9
