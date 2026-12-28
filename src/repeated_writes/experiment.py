"""Paired simulation. Test truths enter scoring after all laws have been constructed."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np,sys,time,json
import rewrite as r, turns as tr, truth, study as sc, estimator as old, population as previous, settings
BASE=795361853
RATE=(16,256,1024,4096,16384,65536)
def H(p,q):return float(np.linalg.norm(np.sqrt(p)-np.sqrt(q))/np.sqrt(2))
def angles(method,d,choice):
    denom=d if method=='shrink' else np.sqrt(d)
    return tuple(v/denom for v in choice[method])
def state_law(x):return np.einsum('ij,ij->j',x,x)
def test(g,X,choice):
    d=g.d
    src=tr.source(g,X);f=r.fit_source(g,src)
    a,b=angles('coherent',d,choice)
    ad,bd=angles('dephased',d,choice)
    steps=f.specs(a,b);ids,x=r.propagate(g,f.s,steps)
    q=state_law(x)
    table=r.reflect(g,f.s,steps)
    reverse=f.exact(a,b,reverse=True)
    matched=r.combine(table,a,b)
    de=r.combine(table,ad,bd)
    sh=r.shrink(g,f.s,f.specs(*angles('shrink',d,choice)))
    single=f.exact(*angles('independent',d,choice),axis='local')
    coupled_off=f.exact(a,b,axis='local')
    unsheared=r.fit_source(g,src,'F').exact(a,b)
    C=tr.Features(g,src).build(1.)
    prior=previous.Memory(g,C.p,r.W(C.s),previous.support(g)*C.wp,d,settings.A,settings.T)
    # At each partial depth, compare to the matched coherent amplitudes on precisely this subsequence.
    mid=(d+1)//2
    half=f.exact(a,b,rounds=mid)
    if mid==1:halfdep=half
    else:halfdep=f.dephased(a,b,rounds=mid)
    first=f.exact(a,b,rounds=1)
    assert H(first,f.dephased(a,b,rounds=1))<1e-10
    # Two laps with total sum of squared rotation angles held constant, and with fixed angles.
    twice=f.exact(a/np.sqrt(2),b/np.sqrt(2),rounds=2*d)
    fixed=f.exact(a,b,rounds=2*d)
    probs=dict(coherent=q,matched=matched,dephased=de,shrink=sh,independent=single,local_matched=coupled_off,
               reverse=reverse,unsheared=unsheared,first=first,half=half,halfdep=halfdep,twice=twice,
               fixed_twice=fixed,gradient=C.p,pilot=src[0]**2,dual=C.shrink(.30,.20),overlap=old.classical(C),
               prior=previous.compact(prior))
    # State-specific witnesses. Test same-coordinate projectors and all cross-coordinate pairs.
    u=r.W(f.s);v=state_law(r.W(x))
    z=[r.proj(g,f.s,step) for step in steps]
    comm=[];same=[]
    for i in range(0,len(steps),2):
        for j in range(1,len(steps),2):
            k=np.linalg.norm(r.proj(g,z[j],steps[i])-r.proj(g,z[i],steps[j]))
            comm.append(k)
            if j==i+1:same.append(k)
    eig=np.linalg.eigvalsh(x@x.T);eig=eig[eig>1e-14]
    info=dict(comm=float(max(comm)),same=float(max(same)),order=H(q,reverse),interference=H(q,matched),
              halfinterference=H(half,halfdep),motion=H(q,C.p),changed=H(q,unsheared),coupling=H(q,coupled_off),
              spectral_TV=float(.5*sum(abs(v-u*u))),entropy=float(-eig@np.log2(eig)),rank=int(len(eig)),
              numW=sum(int(np.any(t)) for t in f.wm),numS=sum(int(np.any(t)) for t in f.fm))
    return probs,info
def job(i,n,offset,count):
    name,d,b=truth.CASES[i];g=r.Grid(d,b)
    weights=np.load('weights_'+name+'.npy');w=weights.mean(0);choice=sc.read('choice.json')
    out=[]
    for j in range(offset,offset+count):
        seed=BASE+1000000*i+n+181*j;X=truth.data(name,g,n,seed)
        p,inf=test(g,X,choice)
        res={k:truth.assess(v,weights)['H'] for k,v in p.items()}
        Hquad=lambda q:np.sqrt(np.maximum(0.,1.-weights@np.sqrt(q)))
        quad={k:(Hquad(p['coherent'])-Hquad(p[k])).tolist() for k in ('matched','dephased','shrink','prior')}
        rng=np.random.default_rng(seed+75423)
        for rate in RATE:
            L=g.M*rate
            for k in ('coherent','dephased'):
                hh=rng.multinomial(L,p[k],size=6)/L
                res[k+str(rate)]=float(np.mean(np.sqrt(np.maximum(0,1-np.sqrt(hh)@w))))
        out.append(dict(case=name,n=n,seed=seed,res=res,info=inf,quad=quad))
    return out
def prep(i):
    name,d,b=truth.CASES[i]
    np.save('weights_'+name+'.npy',truth.continuous_weights(name,r.Grid(d,b)))
def average(rows,k):return np.mean([z['res'][k] for z in rows])
def comp(rows,key,base):
    y=np.array([z['res'][key]-z['res'][base] for z in rows])
    return sc.interval(rows,key,base),[int(sum(y<-1e-12)),int(sum(abs(y)<=1e-12)),int(sum(y>1e-12))]
def report(rows):
    assert len({r['seed'] for r in rows})==len(rows)==576
    assert not {r['seed'] for r in rows}&{r['seed'] for r in sc.read('development.json')}
    print('Primary. N',len(rows),'mean H, coherent minus comparison, paired nominal 95% CI and wins ties losses')
    for k in rows[0]['res']:
        if k[-1].isdigit():continue
        print(k,'%.10f'%average(rows,k),*comp(rows,'coherent',k))
    for k in ('coherent','matched','dephased','gradient','shrink','prior','dual','independent'):
        print('mean squared H',k,np.mean([r['res'][k]**2 for r in rows]))
    for rate in RATE:
        k='coherent'+str(rate)
        print(rate,average(rows,k),average(rows,'dephased'+str(rate)),'vs same budget deph, dual, shrink',*[sc.interval(rows,k,key) for key in ('dephased'+str(rate),'dual','shrink')])
    for k in rows[0]['info']:
        x=np.array([r['info'][k] for r in rows]);print(k,'min mean median max count >1e-10',min(x),x.mean(),np.median(x),max(x),sum(x>1e-10))
    for k in rows[0]['quad']:print('quadrature SE',k,np.std(np.mean([r['quad'][k] for r in rows],0),ddof=1)/np.sqrt(8))
    for name,*_ in truth.CASES:
        z=[r for r in rows if r['case']==name]
        print(name,'noncommuting',sum(r['info']['comm']>1e-10 for r in z),
              'vs retuned, matched, dual, shrink, prior, twice',*[sc.interval(z,'coherent',k) for k in ('dephased','matched','dual','shrink','prior','twice')])
if __name__=='__main__':
    if '--read' in sys.argv:report(sc.read('results.json'));sys.exit()
    tic=time.perf_counter()
    with ProcessPoolExecutor(max_workers=10) as pool:
        list(pool.map(prep,range(6)))
        if '--prep' in sys.argv:sys.exit()
        futures=[pool.submit(job,i,n,offset,4) for i in (3,1,2,5,4,0) for n in truth.SIZES for offset in range(0,48,4)]
        rows=[]
        for f in as_completed(futures):
            rows+=f.result()
            if len(rows)%48==0:print('done',len(rows),round(time.perf_counter()-tic,2),flush=True)
    rows.sort(key=lambda z:z['seed']);report(rows)
    if '--save' in sys.argv:Path('results.json').write_text(json.dumps(rows,separators=(',',':')))
    else:
        for z,w in zip(rows,sc.read('results.json')):
            assert z['seed']==w['seed'] and max(abs(z['res'][k]-v) for k,v in w['res'].items())<1e-9
