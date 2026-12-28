"""Fresh holdout. All controls and hyperparameters fixed before generating the new observations."""
import numpy as np,study as sc,truth,sectors as st, correlation as co,model,live
from roots import Grid
T=1.;TC=4.;BASE=938304187
def dist(q,r):return float(np.linalg.norm(np.sqrt(q)-np.sqrt(r))/np.sqrt(2))
def rank(y):
    a=co.local(y)
    return (a>1.e-14).sum(1).tolist(),(1./(a*a).sum(1)).tolist()
def bound(q,h,a,L):
    # Per data set certificate for empirical XOR histogram, independent repetitions.
    A=(2-h*h)/(8*h)
    C=np.sum(L*a*np.sqrt(q)*(1-q)/(8*(2*L*q+1-q)))
    sup=np.sqrt(max(0.,1.-np.sqrt(np.sort(a*a)[-L:].sum())))
    return [float(A),float(C),float(sup)]
def trial(g,name,n,seed,weights):
    X=truth.data(name,g,n,seed);s,b,_,hist=st.pilots(g,X);b0=b/np.linalg.norm(b)
    P=co.Plan(s,b);s0,mask=co.coarse(s);C=co.Plan(s0,b)
    H=lambda q:truth.assess(q,weights)['H']
    state=P.state(T);q=co.read(state);cg=C.state(TC);qg=co.read(cg)
    sym=co.sym_law(P,T);fact=co.factor(P,T);rev=P.law(T,'backwards')
    gradient=sc.tangent(g,s,b0)
    p=dict(pilot=s*s,blend=st.norm2(.75*s+.25*b),prior_tangent=gradient,
           prior_frozen=live.law(g,s,b0,eta=.1875,frozen=True),
           histogram=st.norm2(np.sqrt(g.counts(X))),uniform=np.full(g.M,1/g.M),
           reuse=q,once=P.law(.5,'once'),same_time_once=P.law(T,'once'),
           symmetric=sym,opposite=P.law(-T),reverse=rev,
           pure=P.pure(.5),factor=fact,
           coarse=s0*s0,coarse_reuse=qg,coarse_pure=C.pure(8.))
    res={k:H(v) for k,v in p.items()}
    rng=np.random.default_rng(seed+573491)
    for r in (16,1024,8192,32768,131072):
        L=r*g.M
        res['shot'+str(r)]=float(np.mean([H(rng.multinomial(L,q)/L) for _ in range(6)]))
    rank0,_=rank(C.h[:,None]*C.c)
    rank1,eff=rank(cg);rf,ef=rank(state)
    # singular values across logical vs offset, independent of rank across arm cuts
    lam=np.linalg.eigvalsh(state@state.T)
    ratios=np.array([np.max(abs(t+t[np.arange(g.M)^d]))/2 for i,d,t in P.specs(T)])
    vals=dict(empirical_drop=st.score(s*s,b0)-st.score(q,b0),
              to_sym=dist(q,sym),to_factor=dist(q,fact),to_reverse=dist(q,rev),move=dist(q,s*s),
              max_asym=ratios.max(),log_B=np.log1p(np.sin(ratios)).sum(),
              rank0=min(rank0),rank1=min(rank1),grow=int(min(np.subtract(rank1,rank0))),
              rank=min(rf),effective=min(ef),schmidt=int(np.sum(lam>1.e-12)),tail=1-lam[-1])
    quad=lambda v:np.sqrt(np.maximum(0.,1.-weights@np.sqrt(v)))
    return dict(case=name,n=n,seed=seed,res=res,info=vals,rank0=rank0,rank1=rank1,full_rank=rf,
                eff=ef,mask=mask,quad=(quad(q)-quad(gradient)).tolist(),
                bound=bound(q,H(q),weights.mean(0),128),
                bound_D=bound(q,H(q),weights.mean(0),g.M))
def job(x):
    i,n,k=x;name,d,bits=truth.CASES[i]
    g=Grid(d,bits);W=truth.continuous_weights(name,g)
    return [trial(g,name,n,BASE+i*1000000+n+37*j,W) for j in range(k,k+12)]
def report(rows):
    print('N',len(rows),'mean H, paired difference from prior_tangent with 95% CI, wins')
    assert len({r['seed'] for r in rows})==576 and not {r['seed'] for r in rows}&{r['seed'] for r in sc.read('test_sample.json')}
    for k in rows[0]['res']:
        print(k,'%.10f'%np.mean([r['res'][k] for r in rows]),sc.interval(rows,k,'prior_tangent'),sum(r['res'][k]<r['res']['prior_tangent'] for r in rows))
    for k in ('pilot','blend','once','same_time_once','symmetric','factor','pure','prior_frozen','opposite','reverse'):
        print('reuse minus',k,sc.interval(rows,'reuse',k),'wins',sum(r['res']['reuse']<r['res'][k] for r in rows))
    for k in ('coarse','coarse_pure'):print('coarse_reuse minus',k,sc.interval(rows,'coarse_reuse',k))
    for k in rows[0]['info']:
        x=np.array([r['info'][k] for r in rows]);print(k,'min mean median max positive',x.min(),x.mean(),np.median(x),x.max(),sum(x>1.e-12))
    print('paired integration SE',np.std(np.mean([r['quad'] for r in rows],0),ddof=1)/np.sqrt(8))
    A,C,sup=np.mean([r['bound'] for r in rows],0);print('128 bound',A,C,sup)
    print('at shots per cell C-A normalized',np.mean([(r['bound_D'][1]-r['bound_D'][0])/(256 if r['case']=='curve' else 4096) for r in rows]))
    for name,d,bits in truth.CASES:
        group=[r for r in rows if name==r['case']]
        print(name,'reuse-prior',sc.interval(group,'reuse','prior_tangent'),'reuse-pilot',sc.interval(group,'reuse','pilot'))
if __name__=='__main__':
    jobs=[(i,n,k) for i in range(6) for n in truth.SIZES for k in range(0,48,12)]
    sc.run(job,jobs,'holdout.json',report)
