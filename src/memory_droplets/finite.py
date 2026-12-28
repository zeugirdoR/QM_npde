"""Finite-shot and order diagnostics for the independently calibrated growing pairs."""
import numpy as np
import population as m, growth, study as sc, truth, timing, checks, experiment
from roots import Grid
RATES=(256,4096,16384,65536)
def job(i):
    name,d,bits=truth.CASES[i];g=Grid(d,bits);w=truth.continuous_weights(name,g)
    ref=[r for r in sc.read('pair.json') if r['case']==name]
    out=[];opts=timing.pair_angles()
    for row in ref:
        n=row['n'];seed=row['seed'];M=2 if n==4096 else 6
        X=truth.data(name,g,n,seed);f=m.learn(X,bits)
        z=growth.pair_tags(f);h=growth.add_pairs(f,z,M);h.a,h.t=opts[M]['coherent']
        q=h.exact();de=m.law(h.grouped(),m.gram(M,*opts[M]['dephased'],False,True))
        H=lambda p:truth.assess(p,w)['H']
        assert abs(H(q)-row['res']['coherentgrow'])<1e-10 and abs(H(de)-row['res']['dephasedgrow'])<1e-10
        r=dict(coherent=H(q),dephased=H(de),dual=row['res']['dual'],order=experiment.dist(q,h.exact(True)),
               aligned=experiment.dist(q,h.exact(False,True)),negative=checks.negative(h),
               main_negative=checks.negative(f),labels=float(len(np.unique(h.labels))),
               reverse=H(h.exact(True)),matched=H(h.exact(False,True)),error=float(np.max(abs(m.compact(h)-q))))
        assert r['error']<1e-12
        rng=np.random.default_rng(seed+174387)
        for rate in RATES:
            for method,law in [('coherent',q),('dephased',de)]:
                hists=rng.multinomial(rate*g.M,law,size=6)/(rate*g.M)
                r[method+str(rate)]=float(np.mean([H(v) for v in hists]))
        out.append(dict(case=name,n=n,seed=seed,res=r))
    return out
def report(rows):
    print('exact and finite shot contrasts')
    for rate in ['']+list(map(str,RATES)):
        k='coherent'+rate
        print(k,*[np.mean([r['res'][j] for r in rows]) for j in (k,'dephased'+rate)],'vs deph and dual',*[sc.interval(rows,k,j) for j in ('dephased'+rate,'dual')])
    for k in ('order','aligned','negative','main_negative','labels','error'):
        x=np.array([r['res'][k] for r in rows])
        print(k,'min median max count >1e-10',min(x),np.median(x),max(x),sum(x>1e-10))
    for k in ('matched','reverse'):
        print('vs',k,sc.interval(rows,'coherent',k))
    for n in truth.SIZES:
        z=[r for r in rows if r['n']==n]
        print(n,'vs dephased and dual',*[sc.interval(z,'coherent',k) for k in ('dephased','dual')])
if __name__=='__main__':sc.run(job,[i for i,(n,d,b) in enumerate(truth.CASES) if d>=4],'finite.json',report)
