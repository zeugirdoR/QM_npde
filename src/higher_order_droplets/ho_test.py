"""Held-out risk, paired differences and finite unconditional readout."""
from ho_models import *
from concurrent.futures import ProcessPoolExecutor
import sys,time,json,il_data as ds,truth,s_test,op_direct
from experiment import average,comp
def H(p,q):return float(np.linalg.norm(np.sqrt(p)-np.sqrt(q))/np.sqrt(2.))
@lru_cache(None)
def config():
    return study.read('ho_policy.json')
def jobs(part):
    base={'main':19418160123,'repeat':20518191234}[part]
    return [dict(case=name,n=n,part=part,seed=base+i*1000000+n+621*j)
        for i,(name,d,b) in enumerate(ds.CASES) for n in truth.SIZES for j in range(24)]
def unit(v):
    pol=config();C=il.Joint(hm.history(v,il.P));t=pol['echo'];u=pol['tri_gap']
    p=echo_poly(C);out={'off':p[0]}
    for deg,k in [(3,'cubic'),(4,'quartic')]:
        for key,z in [(k,t),(k+'_opt',pol[k+'_opt'])]:
            out[key]=positive(power(z,deg)@p[:(3 if deg==3 else 6)])
    for name,z in [('echo',t),('safe',pol['echo_safe']),('gap',pol['echo_gap'])]:
        out[name]=run(C,echo(z));out[name+'_random']=.5*(out[name]+run(C,echo(-z)))
        if name!='safe':out[name+'_deph']=run(C,echo(z),True)
    out['inverse_mix']=.5*(out['echo']+run(C,inv(echo(t))))
    out['random_opt']=density(C,'random_opt',pol);out['deph_opt']=density(C,'deph_opt',pol)
    out['tri']=out['off'] if pol['tri']==0 else density(C,'tri',pol)
    for k,z in [('contrast',u),('small',.03)]:
        q,n=tri_laws(C,z);out[k]=q;out[k+'_neutral']=(q+n)/2
    p=tri_poly(C)
    out['contrast_deph']=run(C,tri(u,(1,1,1)),True)
    for k,z in [('contrast',u),('small',.03)]:
        for d in [2,3]:out[k+str(d)]=tri_approx(p,z,d)
    return out
SHOTS=(1024,16384,262144,1048576,16777216)
SHOT_KEYS=['echo','echo_random','echo_deph','off']
PAIRS=[('echo',k) for k in ['off','cubic','quartic','cubic_opt','quartic_opt','echo_random','inverse_mix','echo_deph','random_opt','deph_opt','dual','quad']]+[('safe','off'),('safe','safe_random'),('gap','gap_random'),('gap','off'),('gap','gap_deph'),('contrast','contrast_neutral'),('contrast','contrast_deph'),('contrast','contrast2'),('contrast','contrast3'),('contrast','off'),('small','small_neutral'),('small','small2'),('small','small3'),('small','off')]
def job(row):
    g,X,W,folds=ds.data(row);w=W.mean(0)
    parts=[unit(v) for v in folds]
    q={k:np.mean([p[k] for p in parts],0) for k in parts[0]}
    q.update(s_test.controls(g,X))
    for k,v in q.items():
        assert v.min()>=0. and abs(v.sum()-1)<1e-10,k
    diag={k+'_'+l:H(q[k],q[l]) for k,l in PAIRS}
    res={k:float(np.sqrt(max(0.,1-np.sqrt(v)@w))) for k,v in q.items()}
    se={k:(np.sqrt(np.maximum(0.,1-W@np.sqrt(q['echo'])))-np.sqrt(np.maximum(0.,1-W@np.sqrt(q[k])))).tolist()
        for k in ['off','cubic','quartic','echo_random','echo_deph']}
    if row['part']=='main':
        rng=np.random.default_rng(row['seed']+818191)
        for k in SHOT_KEYS:
            for n in SHOTS:
                est=sum(rng.multinomial(n//len(parts),p[k],size=5) for p in parts)/n
                res[k+str(n)]=float(np.sqrt(np.maximum(0.,1.-np.sqrt(est)@w)).mean())
    return dict(row,res=res,se=se,diag=diag)
def report(rows):
    part=rows[0]['part'];used=set(study.read('il_excluded.json'))
    for x in ('main','rep','large'):used.update(y['seed'] for y in ds.jobs(x))
    for x in ('main','repeat'):
        if x!=part:used.update(y['seed'] for y in jobs(x))
    seeds={r['seed'] for r in rows}
    assert len(seeds)==len(rows)==len(jobs(part)) and not seeds&used
    for stress in [False,True]:
        w=[r for r in rows if r['case'].startswith('sign')==stress]
        print(part,'higher' if stress else 'ordinary',len(w),'mean H and I')
        iw=[dict(r,res={k:4*v*v for k,v in r['res'].items()}) for r in w]
        for k in w[0]['res']:
            if k not in [x+str(y) for x in SHOT_KEYS for y in SHOTS]:print(k,'%.12f %.12f'%(average(w,k),average(iw,k)))
        for a,b in PAIRS:
            v,wt=comp(w,a,b);i,_=comp(iw,a,b)
            print('vs',a,b,'dH',v,'dI',i,'W/T/L',wt,'dist',np.mean([r['diag'][a+'_'+b] for r in w]))
        for k in w[0]['se']:print('integral SE',k,np.std(np.mean([r['se'][k] for r in w],axis=0),ddof=1)/np.sqrt(8))
        if part=='main':
            for n in SHOTS:print('shots',n,*[average(w,k+str(n)) for k in SHOT_KEYS])
        for case in sorted(set(z['case'] for z in w)):
            v=[z for z in w if z['case']==case]
            print(case,'echo off cubic quartic even deph dual', *[average(v,j) for j in ('echo','off','cubic','quartic','echo_random','echo_deph','dual')])
if __name__=='__main__':
    part='repeat' if '--repeat' in sys.argv else 'main'
    path='ho_'+part+'.json'
    if '--read' in sys.argv:report(study.read(path));sys.exit()
    rows=[];t0=time.perf_counter()
    with ProcessPoolExecutor(10) as pool:
        for row in pool.map(job,jobs(part)):
            rows.append(row)
            if len(rows)%48==0:print(len(rows),'elapsed',round(time.perf_counter()-t0,1),flush=True)
    report(rows)
    if '--save' in sys.argv:Path(path).write_text(json.dumps(rows,separators=(',',':')))
    else:
        for r,v in zip(rows,study.read(path),strict=True):
            assert r['seed']==v['seed'] and max(abs(a-v['res'][k]) for k,a in r['res'].items())<2.e-9
