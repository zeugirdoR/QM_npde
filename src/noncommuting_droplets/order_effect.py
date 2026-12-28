"""Cancel both ordinary dephased order effects and symmetric interference."""
import numpy as np,truth,study as sc,estimator as est,phase,turns as t
from roots import Grid

def job(i):
    name,d,bits=truth.CASES[i];g=Grid(d,bits);W=truth.continuous_weights(name,g)
    out=[]
    for r in sc.read('results.json')[96*i:96*i+96]:
        X=truth.data(name,g,r['n'],r['seed'])
        F=est.learn(X,bits);C=F.C;x,u,v,z,w=C.info()
        h=lambda q:truth.assess(q,W)['H']
        q=F.law();d=F.law('dephased');b=F.law('reverse')
        backwards=C.law(phase.seq('QP',.5,.75),F.tilt,(1,))
        lhs=(q-d)-(b-backwards)
        rhs=2*np.cos(F.tilt)*np.sin(.75)*np.sin(.50)*x*(w-z)
        err=max(abs(lhs-rhs))
        assert err<1.e-12
        # Random-order mixtures are physical and require no outcome conditioning.
        res=dict(main=h(q),deph=h(d),reversed=h(b),deph_reverse=h(backwards),
                 symmetric=h(.5*(q+b)),sym_deph=h(.5*(d+backwards)),
                 paired_order=h(q)-h(b),paired_deph_order=h(d)-h(backwards),
                 interaction=float(.5*np.sum(abs(lhs))),err=float(err))
        assert abs(res['main']-r['res']['coherent'])<1.e-10
        out.append(dict(case=name,n=r['n'],seed=r['seed'],res=res))
    return out
def report(rows):
    for k in rows[0]['res']:print(k,np.mean([r['res'][k] for r in rows]))
    print('Max noncommuting identity error',max(r['res']['err'] for r in rows))
    print('Number with nonzero difference of interference contrasts',sum(r['res']['interaction']>1.e-10 for r in rows))
    for a,b in [('main','symmetric'),('deph','sym_deph'),('paired_order','paired_deph_order')]:
        print(a,'minus',b,sc.interval(rows,a,b))
if __name__=='__main__':sc.run(job,range(6),'order_effect.json',report)
