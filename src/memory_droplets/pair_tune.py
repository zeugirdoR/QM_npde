"""Secondary analysis. Per-size tuning on old samples, evaluated on the same four-family subset."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np,sys,time
import truth, study as sc, population as m, tune, growth
from roots import Grid
TRIAL=[z for z in tune.trial if z[0] in ('coherent','dephased','independent','shared')]
def kernel(M,k,a,t):
    if k=='shared':return m.shared(M,a)
    if k=='independent':return m.independent(M,a)
    return m.gram(M,a,t,False,k=='dephased')
def score(F,K,W):
    return np.sqrt(np.maximum(0.,1.-np.sqrt(m.law(F,K))@W))
def run(M):
    start=time.perf_counter()
    Ks=np.array([kernel(M,*z) for z in TRIAL])
    dev=sc.read('development.json');rows=sc.read('results.json')
    cases=[(name,Grid(d,b)) for name,d,b in truth.CASES if d>=4]
    ref={n:truth.continuous_weights(n,g).mean(0) for n,g in cases}
    fmt=lambda r,g:(m.learn(truth.data(r['case'],g,r['n'],r['seed']),g.bits))
    def feature(r,g):
        f=fmt(r,g)
        h=growth.add_pairs(f,growth.pair_tags(f),M)
        F=h.grouped()
        labels=np.unique(h.labels)
        return F[labels],labels
    stats=[]
    for name,g in cases:
        W=ref[name]
        for r in [r for r in dev if r['case']==name][::4]:
            F,w=feature(r,g)
            # Cache the products F_i F_j for all candidate kernels.
            i,j=np.triu_indices(len(w))
            v=F[i]*F[j]*(1.+(i!=j))[:,None]
            A=Ks[:,w[i],w[j]]
            y=[]
            for a in range(0,len(TRIAL),96):
                probs=A[a:a+96]@v
                assert probs.min()>-1e-11
                y.extend(np.sqrt(np.maximum(0.,1.-np.sqrt(np.maximum(0.,probs))@W)))
            stats.append(y)
    av=np.mean(stats,0)
    best={k:min((av[i],a,t,i) for i,(j,a,t) in enumerate(TRIAL) if j==k)[-1] for k in ('coherent','dephased','independent','shared')}
    print('M=',M,'time',time.perf_counter()-start,{k:TRIAL[i] for k,i in best.items()},flush=True)
    scores=[]
    for name,g in cases:
        for r in [r for r in rows if r['case']==name]:
            F,w=feature(r,g)
            scs={k+str(M):float(score(F,Ks[ix][np.ix_(w,w)],ref[name])) for k,ix in best.items()}
            scores.append(dict(case=name,n=r['n'],seed=r['seed'],res=scs))
    return scores,np.array(stats)
def report(rows,Y):
    for M,arr in enumerate(Y,2):
        av=arr.mean(0)
        print('M=',M,{k:min((av[i],a,t) for i,(j,a,t) in enumerate(TRIAL) if j==k) for k in ('coherent','dephased','independent','shared')})
    for s in ['2','3','4','5','6','grow']:
        k='coherent'+s
        print(s,'mean coherent,dephased,independent,shared,dual',[np.mean([r['res'][j] for r in rows]) for j in (k,'dephased'+s,'independent'+s,'shared'+s,'dual')], 'paired vs dep,ind,shared,dual,2',*[sc.interval(rows,k,j) for j in ('dephased'+s,'independent'+s,'shared'+s,'dual','coherent2')])
if __name__=='__main__':
    import json
    from pathlib import Path
    if '--read' in sys.argv:
        report(sc.read('pair.json'),np.load('pair_dev.npy'));sys.exit()
    with ProcessPoolExecutor(max_workers=5) as pool:res=list(pool.map(run,range(2,7)))
    Y=np.stack([v for z,v in res]);rows=res[0][0]
    other=[r for r in sc.read('growth.json') if 'pair6' in r['res']]
    for i,r in enumerate(rows):
        for z,v in res[1:]:
            assert z[i]['seed']==r['seed'];r['res'].update(z[i]['res'])
        assert other[i]['seed']==r['seed']
        r['res']['dual']=other[i]['res']['dual']
        for k in ('coherent','dephased','independent','shared'):
            r['res'][k+'grow']=r['res'][k+('2' if r['n']==4096 else '6')]
    report(rows,Y)
    if '--save' in sys.argv:
        Path('pair.json').write_text(json.dumps(rows,separators=(',',':')));np.save('pair_dev.npy',Y)
    else:
        np.testing.assert_allclose(Y,np.load('pair_dev.npy'),atol=1.e-9,rtol=0)
        for a,b in zip(rows,sc.read('pair.json')):
            assert a['seed']==b['seed'] and max(abs(b['res'][k]-v) for k,v in a['res'].items())<1.e-9
