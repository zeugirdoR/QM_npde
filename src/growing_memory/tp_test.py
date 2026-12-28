"""Frozen-policy, paired and disjoint test. Inputs to the fit never contain truth."""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import sys,json,time
import numpy as np
import signed as s, s_test,twopop as tp, study, trials,truth,tp_gates
from experiment import H,comp,average
BASE=5311857206
BUDGET=(1024,16384,262144,1048576,16777216)
@lru_cache(None)
def policy(n=0):return study.read('tp_policy.json')[str(n)]
def unit(v,w,rng,n):
    cfg=policy();x,k,ridge,t,gamma,L=cfg['net']
    a=tp.axis(v,x);b=tp.target(v,k);r=a.r;U=a.U;h=r@b
    assert gamma==0
    weights=a.weights(ridge);g=2*np.sqrt(a.J)*(U@b);Kb=(weights*(U@b))@U
    est=h*np.sum(g*g/(a.J+ridge/v.m));assert abs(est-4*h*(b@Kb))<2e-11
    pop=4*h*(w@Kb)
    eps=1e-5
    z,vv,ww,c,net,pin,rev=tp.run(a,b,[(ridge,d,gamma,L) for d in (t,eps,-eps)],True)
    err=np.max(abs((net[1]-net[2])/(2*eps)-2*h*r*Kb))
    assert err<1e-8
    fd=2*((np.sqrt(net[1])-np.sqrt(net[2]))@b)/eps
    assert abs(fd-est)<2e-6,(fd,est)
    q=dict(net=net[0],matched=pin[0],reverse=rev[0],zero=r*r,
        step=tp.step_pinching(a,b,ridge,t,L),root_match=tp.classical(a,b,ridge,h*t))
    for key in ('root','spectral','deph','pair','equal','repeat','smoothed'):
        q[key]=tp.predict(v,cfg[key],key)
    for key in ('net','root','deph'):q['size_'+key]=tp.predict(v,policy(n)[key],key)
    for key in ('pair','repeat'):q[key+'_matched']=tp.predict(v,cfg[key],'deph')
    q['strong']=tp.run(a,b,[ridge,t,.25,L])[0][0]
    q['old_net']=v.law(s_test.policy()['net'])
    q['old_root']=v.law(s_test.policy()['root'],'class')
    gain=lambda law,ref:float(4*((np.sqrt(law)-r)@ref))
    info=dict(est=est,pop=pop,gain=gain(q['net'],b),truth=gain(q['net'],w),
        spec_gain=gain(q['spectral'],b),spec_truth=gain(q['spectral'],w),
        grad_error=err,ignorance_error=abs(fd-est),pos=int(sum(g>1e-12)),neg=int(sum(g< -1e-12)),
        E=len(U),cx=tp_gates.counts(len(r),int(L)*len(U))['cx'],
        h=h,tv=.5*abs(q['net']-q['matched']).sum())
    assert info['spec_gain']>-1.e-10
    for total in BUDGET:
        for key in ('net','deph'):
            q[key+str(total)]=rng.multinomial(total//2,q[key],size=8)/(total//2)
    return q,info
def job(row):
    g,X,W,folds=s.data(row);w=W.mean(0);rng=np.random.default_rng(row['seed']+381712)
    parts,info=zip(*(unit(v,w,rng,row['n']) for v in folds))
    q={k:(parts[0][k]+parts[1][k])*.5 for k in parts[0]}
    q.update(s_test.controls(g,X))
    loss=lambda v:np.sqrt(np.maximum(0.,1.-np.sqrt(v)@w))
    res={k:float(np.mean(loss(tp.normalize(v)))) for k,v in q.items()}
    sep={k:H(q['net'],q[k]) for k in ('root_match','root','matched','zero','spectral')}
    raw=lambda p:np.sqrt(np.maximum(0.,1.-W@np.sqrt(p)))
    num={k:(raw(q['net'])-raw(q[k])).tolist() for k in ('deph','matched','root','zero','quad','full','old_root')}
    return dict(row,res=res,sep=sep,info=info,integration=num)
def report(rows):
    seeds={r['seed'] for r in rows};assert len(seeds)==len(rows)==768 and not seeds&set(study.read('tp_excluded.json'))
    for stress in (False,True):
        w=[r for r in rows if r['case'].startswith('sign')==stress]
        print('STRESS' if stress else 'ORDINARY',len(w),'H, net minus other, 95%, W/T/L')
        for k in w[0]['res']:
            if k[-1].isdigit():continue
            print(k,'%.11f'%average(w,k),*comp(w,'net',k))
        for key,baseline in [('size_net','size_deph'),('size_net','size_root'),('pair','pair_matched'),('repeat','repeat_matched')]:
            print(key,'vs',baseline,*comp(w,key,baseline))
        for t in BUDGET:
            a,b='net'+str(t),'deph'+str(t);print('shots',t,average(w,a),average(w,b),study.interval(w,a,b))
        for k in w[0]['sep']:
            v=[r['sep'][k] for r in w];print('H gap',k,np.mean(v),np.median(v),max(v))
        for k in w[0]['info'][0]:
            v=np.array([u[k] for r in w for u in r['info']]);print('split',k,np.mean(v),np.median(v),max(v),sum(v>1.e-12),sum(v< -1.e-12))
        for k in w[0]['integration']:print('quadrature SE',k,np.std(np.mean([r['integration'][k] for r in w],0),ddof=1)/np.sqrt(8))
        for name in sorted({r['case'] for r in w}):
            v=[r for r in w if r['case']==name]
            print(name,'net matched deph root full quad dual',*[round(average(v,k),9) for k in ('net','matched','deph','root','full','quad','dual')])
        for n in truth.SIZES:
            v=[r for r in w if r['n']==n]
            print(n,'vs matched deph root zero quad dual',*[study.interval(v,'net',k) for k in ('matched','deph','root','zero','quad','dual')])
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('tp_results.json'));sys.exit()
    jobs=[dict(case=trials.CASES[i][0],seed=BASE+i*1000000+n+239*j,n=n) for i in range(9) for n in truth.SIZES for j in range(48 if i<6 else 32)]
    assert not set(r['seed'] for r in jobs)&set(study.read('tp_excluded.json'))
    with ProcessPoolExecutor(6) as pool:rows=list(pool.map(job,jobs,chunksize=2))
    report(rows)
    if '--save' in sys.argv:Path('tp_results.json').write_text(json.dumps(rows,separators=(',',':')))
    else:
        for r,v in zip(rows,study.read('tp_results.json'),strict=True):
            assert r['seed']==v['seed'] and max(abs(a-v['res'][k]) for k,a in r['res'].items())<2.e-9
