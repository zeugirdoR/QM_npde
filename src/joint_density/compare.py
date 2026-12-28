"""Fixed and validation-selected AB estimators. Paired with fixed and fresh seeds."""
import sys,json
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.stats import t
import fast_control,truth,fast_ab,routed
from roots import Grid,validation_loss
from routed import metrics,pilot,legacy
def rules(g):return ['fourier','cosine','empirical']+list(range(g.bits))
def mix(g,p,mode):
    if mode=='base':return p
    return fast_ab.law(g,np.sqrt(p),mode,True)

def choose(g,tr,va,n,seed):
    # Choose the pilot from the same dictionary as the classical comparator.
    key=min(rules(g),key=lambda k:validation_loss(fast_control._candidate(g,tr,k),va))
    train=fast_control._candidate(g,tr,key);p=fast_control._candidate(g,n,key)
    modes=['base','weak','AB','BA']
    cand=[mix(g,train,k) for k in modes]
    rng=np.random.default_rng(seed+669032);T=16*g.M
    est=[rng.multinomial(T,v)/T for v in cand]
    i=min(range(len(modes)),key=lambda j:validation_loss(cand[j],va))
    j=min(range(len(modes)),key=lambda j:validation_loss(est[j],va))
    return p,modes[i],modes[j],key

def run(g,W,case,N,seed):
    X=truth.data(case,g,N,seed)
    tr,va,n=g.split(X)
    p,ideal,finite,rule=choose(g,tr,va,n,seed)
    assert np.allclose(p,fast_control.fit(g,X),rtol=0,atol=1e-14)
    calc=lambda q:metrics(g,W,q,seed+233333)
    models={'selector':p,'jeff':pilot(n),'empirical':n/N,
            'old_sum':fast_ab.law(g,legacy(n),'AB',False),
            'old_router':fast_ab.law(g,legacy(n),'AB',True)}
    for mode in ['weak','AB','BA']:
        models['root_'+mode]=mix(g,pilot(n),mode)
        models['sel_'+mode]=mix(g,p,mode)
    res={k:calc(q) for k,q in models.items()}
    for key,name in [('tuned',ideal),('tuned_shots',finite)]:
        res[key]=res['selector' if name=='base' else 'sel_'+name]
    return dict(seed=seed,case=case,n=N,ideal=ideal,finite=finite,rule=rule,res=res)

def interval(x):
    h=t.ppf(.975,len(x)-1)*np.std(x,ddof=1)/np.sqrt(len(x))
    return np.round([np.mean(x),np.mean(x)-h,np.mean(x)+h],7)
def summary(rows):
    for key in ('ideal','finite'):print(key,'strength selection',Counter(r[key] for r in rows))
    print('method   exact 16D 128D   paired difference from exact selector (exact and then 16D with intervals), 16D wins')
    for name in rows[0]['res']:
        v=np.array([r['res'][name] for r in rows])
        x=v-np.array([r['res']['selector'][0] for r in rows])[:,None]
        print(name,v.mean(0).round(7),interval(x[:,0]),interval(x[:,1]),int(sum(x[:,1]<0)))
    for case,d,b in truth.CASES:
        s=[r for r in rows if r['case']==case]
        print(case,'exact selector / AB, tuned exact / tuned shot selection + 16D', np.round(np.mean([[r['res'][k][j] for k,j in [('selector',0),('sel_AB',0),('tuned',0),('tuned_shots',1)]] for r in s],0),6))

def bench():
    old=json.load(open('wide.json'))
    n1=[];n2=[]
    for l,(law,d,b) in enumerate(truth.CASES):
        g=Grid(d,b);W=truth.continuous_weights(law,g)
        for N in truth.SIZES:
            for j in range(6):
                r=run(g,W,law,N,1732350103+100000*l+N+j*31)
                o=old[len(n1)]
                assert r['seed']==o['seed'] and abs(r['res']['selector'][0]-o['grid'])<1.e-10
                n1.append(r)
            for j in range(12):
                n2.append(run(g,W,law,N,41218607+100000*l+N+j*11))
        print(law,len(n1),len(n2),flush=True)
    assert len(set(r['seed'] for r in n1+n2))==216
    return [n1,n2]
if __name__=='__main__':
    file=Path('compare.json')
    if '--read' in sys.argv:rows=json.loads(file.read_text())
    else:
        rows=bench()
        if '--save' in sys.argv:file.write_text(json.dumps(rows,separators=(',',':')))
        else:
            saved=json.loads(file.read_text())
            for f,r in zip(rows,saved):
                assert len(f)==len(r)
                for x,y in zip(f,r):
                    for k in ('seed','case','n','ideal','finite','rule'):assert x[k]==y[k]
                    for k in x['res']:assert np.allclose(x['res'][k],y['res'][k],atol=1e-10,rtol=0)
    for f in rows:
        print(len(f),'datasets')
        summary(f)
