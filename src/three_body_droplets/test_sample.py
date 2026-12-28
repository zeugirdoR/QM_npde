"""Fresh paired observations, all settings fixed before generating these rows."""
from pathlib import Path
import numpy as np,json,time,sys
import study as sc, live as l,truth,sectors as st
from roots import Grid
STEP=.375
def make(g,X):
    C,b=sc.precompute(g,X);s=C.s
    y=C.core(STEP);rho=C.reduced(y);q=C.read(rho.mean(0))
    methods=sc.fixed(C,b)
    methods.update(three=q,linear=C.gradient(STEP),local=C.exact_local(STEP),
        product=C.product(STEP),mean_field=C.product(STEP,refresh=True),
        reverse=C.law(-STEP),fine=C.law(STEP,slices=2),prior_live=l.law(g,s,C.b,eta=.25))
    pur=(rho*rho).sum((1,2))
    stats=dict(min_impurity=float(1-pur.max()),max_impurity=float(1-pur.min()),
          change=float(st.score(s*s,C.b)-st.score(q,C.b)),strength=C.strength,
          h_move=float(np.linalg.norm(s-np.sqrt(q))/np.sqrt(2)),
          h_product=float(np.linalg.norm(np.sqrt(q)-np.sqrt(methods['product']))/np.sqrt(2)),
          h_halfstep=float(np.linalg.norm(np.sqrt(q)-np.sqrt(methods['fine']))/np.sqrt(2)))
    return methods,stats
def trial(g,case,N,seed,W):
    X=truth.data(case,g,N,seed)
    P,stats=make(g,X);H=lambda q:truth.assess(q,W)['H']
    res={k:H(q) for k,q in P.items()}
    rng=np.random.default_rng(seed+573491);q=P['three']
    for r in (16,1024,8192,32768,131072):
        L=r*g.M
        res['shot'+str(r)]=float(np.mean([H(rng.multinomial(L,q)/L) for _ in range(6)]))
    quad=lambda v:np.sqrt(np.maximum(0.,1.-W@np.sqrt(v)))
    return dict(case=case,n=N,seed=seed,res=res,info=stats,quad=(quad(q)-quad(P['prior_tangent'])).tolist())
def job(x):
    i,n,k=x;name,d,bits=truth.CASES[i]
    g=Grid(d,bits);W=truth.continuous_weights(name,g)
    return [trial(g,name,n,1685101403+i*1000000+n+131*j,W) for j in range(k,k+12)]
def report(rows):
    print('Independent observations',len(rows),'mean continuous H, difference vs prior gradient, wins')
    assert not {r['seed'] for r in rows}&{r['seed'] for r in sc.read('replication.json')}
    for k in rows[0]['res']:
        print(k,'%.10f'%np.mean([r['res'][k] for r in rows]),sc.interval(rows,k,'prior_tangent'),sum(r['res'][k]<r['res']['prior_tangent'] for r in rows))
    for k in ['pilot','blend','linear','local','product','mean_field','prior_live','prior_frozen','reverse','fine']:
        print('three minus',k,sc.interval(rows,'three',k),'wins',sum(r['res']['three']<r['res'][k] for r in rows))
    for k in rows[0]['info']:
        v=np.array([r['info'][k] for r in rows]);print(k,'min mean median max >1e-12',min(v),v.mean(),np.median(v),max(v),sum(v>1.e-12))
    print('integration SE',np.std(np.mean([r['quad'] for r in rows],0),ddof=1)/np.sqrt(8))
    for name,d,bits in truth.CASES:
        subset=[r for r in rows if r['case']==name]
        print(name,'three-prior_grad',sc.interval(subset,'three','prior_tangent'),'three-product',sc.interval(subset,'three','product'))
if __name__=='__main__':
    jobs=[(i,n,k) for i in range(6) for n in truth.SIZES for k in range(0,48,12)]
    sc.run(job,jobs,'test_sample.json',report)
