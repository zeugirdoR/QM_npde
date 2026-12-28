"""Matched and independently tuned controls on independent observations."""
import sys,json
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import dynamic as dy,twopop as tp,recombine as rc,study,signed as sg,s_test,trials,truth,turns
from experiment import H,average,comp
BASE=9245961372
SHOTS=(1024,16384,262144,1048576,16777216)
@lru_cache(None)
def policy():return study.read('rc_policy.json')
def unit(v,truthw,rng,shots=True):
    cfg=policy();ax=tp.axis(v,.93);b=tp.target(v,0);r=ax.r;F=dy.Frame(r)
    times=sorted({1.,1.55,*[p[0] for p in cfg.values()]});V,S=dy.seed(ax,b,times)
    def state(p):return V[times.index(p[0])],S[times.index(p[0])]
    def run(p):
        u,s=state(p)
        return {k:y[0] for k,y in rc.laws(F,u,s,p[1:]).items()}
    p=cfg['net'];t,beta,delta,gamma,eta=p
    u,s=state(p);a,w=dy.fields(F,u,s)
    q={('matched_'+k if k in ('deph','return_only','filtered','scalar') else k):z for k,z in run(p).items()}
    for k in ('deph','return_only','filtered','scalar','identity','product','echo','reverse_only','free'):
        q[k]=run(cfg[k])[k if k in ('deph','return_only','filtered','scalar') else 'net']
    q['no_mixer']=run([t,beta,delta,0.,0.])['net']
    q['no_dependence']=run([t,beta,delta,gamma,0.])['net']
    q['no_tag_old']=dy.laws(F,u,s,dy.paths(F.m,beta,delta,F.m))['net'][0]
    old_v,old_s=state([1.55])
    q['previous_dynamic']=dy.laws(F,old_v,old_s,dy.paths(F.m,.35,1.2,F.m))['net'][0]
    q['old_damp']=(old_v@old_v)*r*r+old_s**2+2*(r@b)*np.cos(.55)**3*r*old_s
    q['zero']=r*r
    q['root']=tp.classical(ax,b,.01,.5)
    Q,Qd,G,c,z=rc.contract(F,a,w,p[1:])
    m=s@s;A=np.linalg.norm(a)
    y=F.apply(w*G[0],True)/A
    mu=m-y@y
    q['surrogate']=tp.normalize((A*r+y)**2+mu*r*r)
    h=a[0];z0=F.apply(w*z[0],True)
    q['return_damp']=tp.normalize((np.sqrt(max(0.,1.-h*h-z0@z0)))**2*r**2+(h*r+z0)**2)
    if shots:
        for n in SHOTS:
            for k in ('net','matched_deph','deph'):
                q[k+str(n)]=rng.multinomial(n//2,q[k],size=8)/(n//2)
    tv=lambda k:float(.5*abs(q['net']-q[k]).sum())
    assert tv('surrogate')<=mu+1e-10
    assert tv('matched_return_only')<=np.linalg.norm(a[1:])*np.linalg.norm(s)+1e-10
    assert max(abs(q['return_damp']-q['matched_filtered']))<1e-10
    del q['return_damp']
    gain=lambda ref,k:float(4*(np.sqrt(q['net'])-np.sqrt(q[k]))@ref)
    # How much of the signed effect of the mixer remains when only the B=0 return contributes?
    mean_z=float((w*w)@z[0]/m) if m>1.e-22 else 0.
    spread=float(np.sqrt((w*w)@((z[0]-mean_z)**2)/m)) if m>1.e-22 else 0.
    info=dict(E=len(ax.U),mass=m,tv_deph=tv('matched_deph'),tv_reference=tv('reference'),
        tv_nonzero=tv('matched_return_only'),tv_surrogate=tv('surrogate'),mu=mu,
        filter_mean=mean_z,filter_sd=spread,training=gain(b,'zero'),population=gain(truthw,'zero'),
        recombine_train=gain(b,'matched_deph'),recombine_true=gain(truthw,'matched_deph'))
    return q,info
def job(row):
    g,X,W,folds=sg.data(row);w=W.mean(0);rng=np.random.default_rng(row['seed']+391061)
    parts,info=zip(*(unit(v,w,rng) for v in folds))
    q={k:(parts[0][k]+parts[1][k])*.5 for k in parts[0]}
    q.update(s_test.controls(g,X))
    loss=lambda v:np.sqrt(np.maximum(0.,1.-np.sqrt(v)@w))
    res={k:float(np.mean(loss(tp.normalize(v)))) for k,v in q.items()}
    raw=lambda p:np.sqrt(np.maximum(0.,1.-W@np.sqrt(p)))
    num={k:(raw(q['net'])-raw(q[k])).tolist() for k in ('matched_deph','deph','previous_dynamic','matched_return_only','surrogate','scalar','dual')}
    return dict(row,res=res,info=info,integration=num)
def report(rows):
    seeds={r['seed'] for r in rows}
    assert len(seeds)==len(rows)==768 and not seeds&set(study.read('rc_excluded.json'))
    for stress in (False,True):
        w=[r for r in rows if r['case'].startswith('sign')==stress]
        print('STRESS' if stress else 'ORDINARY',len(w),'mean H, net minus other, 95%, W/T/L')
        for k in w[0]['res']:
            if k[-1].isdigit():continue
            print(k,'%.11f'%average(w,k),*comp(w,'net',k))
        for n in SHOTS:
            a,b,c=[k+str(n) for k in ('net','matched_deph','deph')]
            print('shots',n,average(w,a),average(w,b),average(w,c),study.interval(w,a,b),study.interval(w,a,c))
        for k in w[0]['info'][0]:
            v=np.array([u[k] for r in w for u in r['info']]);print('split',k,np.mean(v),np.median(v),max(v),sum(v>1.e-12),sum(v< -1.e-12))
        for k in w[0]['integration']:print('quadrature SE',k,np.std(np.mean([r['integration'][k] for r in w],0),ddof=1)/np.sqrt(8))
        for name in sorted({r['case'] for r in w}):
            v=[r for r in w if r['case']==name]
            print(name,'net matched_deph deph matched_return_only previous_dynamic dual',*[round(average(v,k),10) for k in ('net','matched_deph','deph','matched_return_only','previous_dynamic','dual')])
        for n in truth.SIZES:
            v=[r for r in w if r['n']==n]
            print(n,'vs matched deph, tuned deph, return only, previous dynamic, dual',*[study.interval(v,'net',k) for k in ('matched_deph','deph','matched_return_only','previous_dynamic','dual')])
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('rc_results.json'));sys.exit()
    jobs=[dict(case=trials.CASES[i][0],seed=BASE+i*1000000+n+457*j,n=n) for i in range(9) for n in truth.SIZES for j in range(48 if i<6 else 32)]
    with ProcessPoolExecutor(6) as pool:rows=list(pool.map(job,jobs,chunksize=2))
    report(rows)
    if '--save' in sys.argv:Path('rc_results.json').write_text(json.dumps(rows,separators=(',',':')))
    else:
        for r,v in zip(rows,study.read('rc_results.json'),strict=True):
            assert r['seed']==v['seed'] and max(abs(a-v['res'][k]) for k,a in r['res'].items())<2.e-9
