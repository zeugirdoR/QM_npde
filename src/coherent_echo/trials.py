"""Matched observation benchmark plus 144 new balanced held-out samples."""
from pathlib import Path
from collections import Counter
import sys,json,time
import numpy as np
from scipy.stats import t
from roots import Grid,validation_loss
import truth,fast_control,routed,protected
from routed import pilot,metrics

def candidates(g,p):
    s=np.sqrt(p)
    return {'base':p,'weak':protected.law(g,s,'weak'),'AB':protected.law(g,s,'AB'),
            'BA':protected.law(g,s,'BA'),'reflected':protected.law(g,s,'AB',reflect=True)}

def trial(g,W,case,n,seed,fresh):
    X=truth.data(case,g,n,seed)
    tr,va,count=g.split(X)
    ctrl,rule=fast_control.fit(g,X,True)
    calc=lambda q:metrics(g,W,q,seed+233333)
    allroot=candidates(g,pilot(count))
    selected=candidates(g,ctrl)
    res={'root_'+k:calc(q) for k,q in allroot.items()}
    res.update({'sel_'+k:calc(q) for k,q in selected.items()})
    res['hist']=calc(count/n)
    choice={}
    if fresh:
        train=fast_control._candidate(g,tr,rule)
        cand=candidates(g,train)
        rng=np.random.default_rng(seed+95573);T=16*g.M
        hist={k:rng.multinomial(T,v)/T for k,v in cand.items()}
        for name,p in [('ideal',cand),('shots',hist)]:
            key=min(p,key=lambda k:validation_loss(p[k],va))
            choice[name]=key
            res[name]=res['sel_'+key]
    return dict(seed=seed,case=case,n=n,rule=rule,res=res,choice=choice)
def interval(x):
    x=np.asarray(x);h=t.ppf(.975,len(x)-1)*np.std(x,ddof=1)/np.sqrt(len(x))
    return np.round([np.mean(x),np.mean(x)-h,np.mean(x)+h],8)
def col(rows,key,j):return np.array([r['res'][key][j] for r in rows])
def summary(rows):
    print(len(rows),'datasets. Columns exact, 16D, 128D H. Differences relative to direct classical selection')
    if rows[0]['choice']:
        for k in ['ideal','shots']:print(k,Counter(r['choice'][k] for r in rows))
    base=col(rows,'sel_base',0)
    for key in rows[0]['res']:
        v=np.array([x['res'][key] for x in rows]);z=v-base[:,None]
        print(key,v.mean(0).round(7),'exact diff',interval(z[:,0]),'16D diff',interval(z[:,1]),'wins',int((z[:,0]<0).sum()),int((z[:,1]<0).sum()))
    for case,_,_ in truth.CASES:
        r=[x for x in rows if x['case']==case]
        print(case,'exact: root / AB / reflected / selector / selector+AB',np.round([col(r,k,0).mean() for k in ('root_base','root_AB','root_reflected','sel_base','sel_AB')],7))
    for k in ('root','sel'):
        for j in [0,1]:
            print(k,j,'AB - uncoupled matched',interval(col(rows,k+'_AB',j)-col(rows,k+'_base',j)))
    if rows[0]['choice']:
        y=np.array([v if r['choice']['shots']=='base' else r['res']['shots'][1] for r,v in zip(rows,base)])
        print('finite adaptive, skip final resampling for zero coupling',y.mean(),interval(y-base))
def bench():
    old=json.load(open('compare.json'))[0];matched=[];fresh=[];now=time.time()
    for l,(case,d,b) in enumerate(truth.CASES):
        g=Grid(d,b);W=truth.continuous_weights(case,g)
        for N in truth.SIZES:
            for j in range(6):
                o=old[len(matched)]
                r=trial(g,W,case,N,o['seed'],False)
                assert r['case']==o['case'] and r['n']==o['n']
                for k,tg in [('root_base','jeff'),('sel_base','selector')]:
                    assert np.allclose(r['res'][k],o['res'][tg],rtol=0,atol=1.e-10)
                r['res']['raw_AB']=o['res']['root_AB']
                matched.append(r)
            for j in range(12):fresh.append(trial(g,W,case,N,145320005+100000*l+N+j*17,True))
        print(case,len(matched),len(fresh),round(time.time()-now,2),flush=True)
    assert len({r['seed'] for r in matched+fresh})==216
    return [matched,fresh]
if __name__=='__main__':
    f=Path('trials.json')
    if '--read' in sys.argv:rows=json.loads(f.read_text())
    else:
        rows=bench()
        if '--save' in sys.argv:f.write_text(json.dumps(rows,separators=(',',':')))
        else:
            old=json.loads(f.read_text())
            for block,saved in zip(rows,old):
                assert len(block)==len(saved)
                for x,y in zip(block,saved):
                    for k in ['seed','n','case','rule','choice']:assert x[k]==y[k]
                    for k in x['res']:assert np.allclose(x['res'][k],y['res'][k],rtol=0,atol=1.e-10)
    for block in rows:summary(block)
