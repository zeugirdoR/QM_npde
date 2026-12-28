"""Independent trials of the high-order endpoint, dephasing and classical comparators."""
from dg_data import *
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from scipy.stats import t as student
import json,sys,time
BUDGET=(64,1024,16384)
def risk(q,w):
    # Stable near a perfect discrete fit. Include unresolved within-cell loss.
    err=np.sqrt(q)-w;remainder=1-w@w
    if abs(remainder)<1e-12:remainder=0.
    return float(np.sqrt(max(0.,.5*(err@err+remainder))))
def job(r):
    hid='a' in r
    if hid:
        g,X,p,truth,a=hidden(r['d'],r['n'],r['a'],r['seed']);w=np.sqrt(p)
    else:g,X,W=old(r);w=W.mean(0)
    ids=g.labels(X);m=len(ids)//2
    mask=discover(g,ids[:m]);char=character(g,mask)
    z=local(g,ids[m:],mask);order0=z.shape[1]
    assert order0==order(g.d)
    b=exchange(z,np.full(order0,np.pi/2));est=score(g,ids[m:],mask)
    assert abs(b-est)<2e-14
    pi=pilot(g,X);u=stratify(None if hid else pi,char)
    rng=np.random.default_rng(r['seed']+87213221)
    # Score a full family of predictions by their two within-stratum affinities.
    v=w*np.sqrt(u);vp=v[char>0].sum();vm=v[char<0].sum()
    def scoreH(beta):
        return np.sqrt(np.maximum(0.,1.-(vp*np.sqrt(1.+beta)+vm*np.sqrt(1.-beta))))
    raw=law(u,char,b);neutral=law(u,char,0.)
    res=dict(chain=risk(raw,w),direct=risk(law(u,char,est),w),dephased=risk(neutral,w),pilot=risk(pi,w),uniform=risk(np.full(g.M,1/g.M),w))
    assert abs(res['chain']**2-scoreH(b)**2)<5.e-13 and abs(res['chain']-res['direct'])<1.e-12
    for name,vv in [('partial',np.sin(np.pi/3)),('v98',.98),('v95',.95)]:
        res[name]=float(scoreH(b*vv**order0))
    for k in [2,3,5]:
        res['trunc'+str(k)]=res['chain'] if k>=order0 else res['dephased']
    for mode,name in [(3,'degree3'),(5,'degree5'),('any','any')]:
        key=discover(g,ids[:m],mode);c=character(g,key)
        # On nonuniform pilots, use the same conditional mapper for the comparison.
        res[name]=risk(law(stratify(None if hid else pi,c),c,score(g,ids[m:],key)),w)
    best=discover(g,ids,'any');ch=character(g,best)
    res['refit']=risk(law(stratify(None if hid else pi,ch),ch,score(g,ids,best)),w)
    res['allrows']=float(scoreH(score(g,ids,mask)))
    if hid:
        c=character(g,truth)
        res['known']=risk(law(neutral,c,score(g,ids,truth)),w)
        # Also test the nonuniform conditional architecture on exactly these rows.
        res['with_pilot']=risk(law(stratify(pi,char),char,b),w)
        assert res['degree3']>=res['uniform']-1e-9
        if order0>5:assert res['degree5']>=res['uniform']-1e-9
    else:
        res['spectral']=risk(spectral(g,X),w)
        res['simple']=risk(law(stratify(None,char),char,b),w)
    if r['part']=='main':
        for S in BUDGET:
            bh=2*rng.binomial(S,np.clip(.5*(1.+b),0.,1.),size=32)/S-1.
            res['compact'+str(S)]=float(scoreH(bh).mean())
            if S in [1024,16384]:
                h=rng.multinomial(S,raw,size=4)/S
                res['hist'+str(S)]=float(np.sqrt(np.maximum(0.,1.-np.sqrt(h)@w)).mean())
    extra={} if not hid else dict(true=truth,hit=mask==truth,sign=a)
    if not hid:
        delta=np.sqrt(np.maximum(0.,1.-W@np.sqrt(raw)))-np.sqrt(np.maximum(0.,1.-W@np.sqrt(neutral)))
        extra['quad']=delta.tolist()
    return dict(r,order=order0,mask=mask,estimate=b,coef=float(-.5*b*(vp-vm)),res=res,**extra)
def avg(rows,k):return float(np.mean([z['res'][k] for z in rows]))
def interval(rows,k='chain',h='dephased',I=False):
    groups={}
    loss=(lambda x:4*x*x) if I else (lambda x:x)
    for r in rows:
        g=(r['case'],r['n'],r.get('a'))
        groups.setdefault(g,[]).append(loss(r['res'][k])-loss(r['res'][h]))
    x=np.array(list(groups.values()));u=x.var(axis=1,ddof=1)/x.shape[1]
    if u.max()<1e-32:return np.repeat(x.mean(),3)
    se=np.sqrt(u.sum())/len(u);df=u.sum()**2/np.sum(u*u/(x.shape[1]-1));b=student.ppf(.975,df)*se
    return np.array([x.mean(),x.mean()-b,x.mean()+b])
def groups(rows):
    for part in ['main','repeat']:
        w=[r for r in rows if r['part']==part]
        for a in [.8,.2]:
            for n in [256,4096]:
                yield part+' hidden '+str(a)+' '+str(n),[x for x in w if x.get('a')==a and x['n']==n]
        for name in ['ordinary','stress']:
            yield part+' '+name,[x for x in w if 'a' not in x and x['case'].startswith('sign')==(name=='stress')]
def report(rows):
    assert len(set(r['seed'] for r in rows))==len(rows)==1888
    excluded=set(json.loads(Path('dg_excluded.json').read_text()))
    assert not excluded.intersection(r['seed'] for r in rows)
    for name,w in groups(rows):
        print(name,len(w),'mean H')
        for k in w[0]['res']:
            print(k,'%.10f'%avg(w,k), 'paired H',interval(w,h=k),'I',interval(w,h=k,I=True) if not k.startswith(('hist','compact')) else '')
        if 'hit' in w[0]:
            print('hit',np.mean([r['hit'] for r in w]))
            for d in sorted(set(x['d'] for x in w)):
                u=[r for r in w if r['d']==d]
                print('d',d,'r',order(d),'successes',sum(r['hit'] for r in u),'H=chain,degree3,any,partial,98',*[avg(u,k) for k in ['chain','degree3','any','partial','v98']],'initial coefficient of H^2',np.mean([r['coef'] for r in u]))
        else:
            print('integration se',np.std(np.mean([r['quad'] for r in w],axis=0),ddof=1)/np.sqrt(8))
            for case in sorted(set(x['case'] for x in w)):
                u=[r for r in w if r['case']==case]
                print(case,'order',u[0]['order'],'chain dephased pilot degree3 any spectral',*[avg(u,k) for k in ('chain','dephased','pilot','degree3','any','spectral')])
if __name__=='__main__':
    path=Path('dg_results.json')
    if '--read' in sys.argv:report(json.loads(path.read_text()));sys.exit()
    jobs=sum((rows(part)+ordinary(part) for part in ('main','repeat')),[])
    data=[];start=time.perf_counter()
    with ProcessPoolExecutor(8) as pool:
        for r in pool.map(job,jobs,chunksize=3):
            data.append(r)
            if len(data)%200==0:print('completed',len(data),round(time.perf_counter()-start,1),flush=True)
    report(data)
    if '--save' in sys.argv:path.write_text(json.dumps(data,separators=(',',':')))
    else:
        for rec,oldrow in zip(data,json.loads(path.read_text()),strict=True):
            assert rec['seed']==oldrow['seed'] and max(abs(v-oldrow['res'][k]) for k,v in rec['res'].items())<1e-9
