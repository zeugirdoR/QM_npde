"""Frozen, paired, stratified trials on ordinary and high-interaction inputs."""
import sys,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import many,turns,truth,study,combo,rewrite,experiment,cubic,fast_control,model
from roots import Grid
from experiment import comp,average
from functools import lru_cache
BASE=1934201343
STRESS=[('sign'+str(2*k),2*k,1) for k in (2,4,6)]
CASES=truth.CASES+STRESS
RATES=(16,256,4096,65536)

def chars(k,h=None):
    if h is None:h=k//2
    r=1<<k
    z=np.arange(r);pop=np.array([int(i).bit_count()&1 for i in z])
    parity=pop[z% (1<<h)]
    w=z>>h
    return 1.-2.*(parity[:,None]^parity[None,:]^pop[w[:,None]&w[None,:]])
def signlaw(k,sgn=1,eta=.8,h=None):
    return (1+sgn*eta*chars(k,h).T.ravel())/(1<<(2*k))
def sample(name,g,n,seed):
    if not name.startswith('sign'):
        return truth.data(name,g,n,seed),np.load('weights_'+name+'.npy')
    p=signlaw(g.d//2,1 if seed%2==0 else -1)
    rng=np.random.default_rng(seed)
    z=rng.choice(g.M,n,p=p)
    X=(((z[:,None]>>np.arange(g.d))&1)+rng.random((n,g.d)))*.5
    return X,np.tile(np.sqrt(p),(8,1))

@lru_cache(None)
def config():
    cfg=study.read('frozen.json')
    return cfg['coherent'],cfg['dephased'],cfg['tangent'],study.read('combo.json'),study.read('choice.json')
def numerical_rank(F):
    a=np.linalg.svd(F,compute_uv=False)
    if np.linalg.norm(a)<1e-13:return 0,0
    return int(np.sum(a>a[0]*1.e-10)),1+int(np.searchsorted(np.cumsum(a*a),.99*(a@a)))

def methods(X,g):
    (u,sg),b,e,z,old=config()
    src=turns.source(g,X);p=src[2];k=g.bits*(g.d//2)
    D,F,T,mu=many.components(p,k)
    q=many.exact(p,k,u,sg);block=many.exact(p,k,u,sg,'block')
    reverse=many.exact(p,k,u,-sg)
    deph=many.exact(p,k,b**.25,sg,'block')
    all_u=1-np.sqrt(1-2*np.sqrt(b))
    assert np.max(abs(deph-many.exact(p,k,all_u,sg,'all')))<1e-13
    assert np.max(abs(.5*(q+reverse)-block))<1e-13
    # Independent classical construction from the two pulse weights, no joint state.
    M=np.sqrt(p).reshape(-1,1<<k)
    Z=M@(M.T@M); purity=np.sum(M*Z)
    Xjoint=np.outer((M*M).sum(1),(M*M).sum(0))
    classical=(1-u**4)*M**2+u**4*Xjoint+2*sg*(1-u)*u**2*(1-3*u)*M*(Z-purity*M)
    assert np.max(abs(classical.ravel()-q))<1.e-12
    assert abs(F.sum())<1.e-12
    a1,a2=numerical_rank(F.reshape(-1,1<<k))
    info=dict(rank=a1,rank99=a2,mu=mu,rows=1<<k,
              norm1=float(abs(F).sum()),contrast=float(abs(q-block).sum()*.5),
              classical_error=float(np.max(abs(classical.ravel()-q))))
    values=dict(coherent=q,reverse=reverse,block=block,all=many.exact(p,k,u,sg,'all'),
        dephased=deph,gradient=p,tangent=many.tangent(p,k,e),combined=combo.apply(p,k,*z),
        dual=turns.Features(g,src).build(1.).shrink(.30,.20),
        cubic=cubic.approx(rewrite.fit_source(g,src),*experiment.angles('coherent',g.d,old)),
        selector=fast_control.fit(g,X))
    return values,info

def job(task):
    i,n,off=task;name,d,b=CASES[i];g=Grid(d,b);rows=[]
    for j in range(off,off+4):
        seed=BASE+1_000_000*i+n+163*j
        X,W=sample(name,g,n,seed);vals,info=methods(X,g)
        assert all(q.min()>=0 and abs(q.sum()-1)<1e-10 for q in vals.values())
        w=W.mean(0);loss=lambda q:np.sqrt(np.maximum(0.,1.-np.sqrt(q)@w))
        res={k:float(loss(v)) for k,v in vals.items()}
        qr=lambda q:np.sqrt(np.maximum(0.,1.-W@np.sqrt(q)))
        quad={key:(qr(vals['coherent'])-qr(vals[key])).tolist() for key in ('block','dephased','combined','cubic','gradient')}
        rng=np.random.default_rng(seed+81811)
        for r in RATES:
            L=g.M*r
            for key in ('coherent','dephased'):
                counts=rng.multinomial(L,vals[key],size=6)
                res[key+str(r)]=float(loss(counts/L).mean())
        rows.append(dict(case=name,n=n,seed=seed,res=res,info=info,quad=quad))
    return rows

def report(rows):
    assert len(rows)==len({x['seed'] for x in rows})==768
    assert not {x['seed'] for x in rows}&{x['seed'] for x in study.read('development.json')}
    for stress in (False,True):
        y=[x for x in rows if x['case'].startswith('sign')==stress]
        print('\n',('Stress' if stress else 'Main'),len(y),'mean H, coherent - comparator [95%], W/T/L, mean H2')
        for k in y[0]['res']:
            if k[-1].isdigit():continue
            interval,counts=comp(y,'coherent',k)
            print(k,'%.10f'%average(y,k),interval,counts,'%.10f'%np.mean([r['res'][k]**2 for r in y]))
        for rate in RATES:
            c='coherent'+str(rate);d='dephased'+str(rate)
            print(rate,'shots/cell',average(y,c),average(y,d),'vs dep',study.interval(y,c,d),'vs combined',study.interval(y,c,'combined'))
        print('quadrature paired standard errors',[(k,float(np.std(np.mean([x['quad'][k] for x in y],0),ddof=1)/np.sqrt(8))) for k in y[0]['quad']])
        for k in y[0]['info']:
            v=np.array([x['info'][k] for x in y])
            print(k,'mean median min max',v.mean(),np.median(v),v.min(),v.max())
        for case in sorted(set(x['case'] for x in y)):
            w=[x for x in y if x['case']==case]
            print(case,'H',average(w,'coherent'),'median ranks',np.median([x['info']['rank'] for x in w]),np.median([x['info']['rank99'] for x in w]),'vs grad,block,dep,combo,cubic',*[study.interval(w,'coherent',k) for k in ['gradient','block','dephased','combined','cubic']])
        for n in truth.SIZES:
            w=[x for x in y if x['n']==n]
            print(n,'vs grad,dep,combo,cubic',*[study.interval(w,'coherent',k) for k in ['gradient','dephased','combined','cubic']])

def main():
    if '--read' in sys.argv:report(study.read('trials.json'));return
    jobs=[(i,n,j) for i in range(len(CASES)) for n in truth.SIZES for j in range(0,48 if i<6 else 32,4)]
    with ProcessPoolExecutor(max_workers=8) as pool:rows=[x for batch in pool.map(job,jobs) for x in batch]
    report(rows)
    if '--save' in sys.argv:Path('trials.json').write_text(json.dumps(rows,separators=(',',':')))
    else:
        for r,s in zip(rows,study.read('trials.json'),strict=True):
            assert r['seed']==s['seed'] and max(abs(v-s['res'][k]) for k,v in r['res'].items())<1.e-9
if __name__=='__main__':main()
