"""Calibrate pulse duration on previously used observations."""
import numpy as np, study as sc, truth, sectors as st, correlation as co
from roots import Grid
TAUS=(.125,.25,.5,1.,2.,4.,8.)
def job(job):
    i,k=job;name,d,bits=truth.CASES[i]
    g=Grid(d,bits);W=truth.continuous_weights(name,g)
    rows=sc.read('test_sample.json')[96*i+k:96*i+k+12]
    result=[]
    for row in rows:
        n,seed=row['n'],row['seed'];X=truth.data(name,g,n,seed)
        s,b,*_=st.pilots(g,X);P=co.Plan(s,b)
        H=lambda q:truth.assess(q,W)['H']
        assert row['case']==name and abs(H(s*s)-row['res']['pilot'])<1.e-10
        res={k:row['res'][k] for k in ('pilot','prior_tangent','blend','three')}
        dv=P.linear()
        for tau in TAUS:
            for mode in ('reuse','once'):res[mode+str(tau)]=H(P.law(tau,mode))
            res['pure'+str(tau)]=H(st.norm2(co.W(P.c+tau*dv)))
        result.append(dict(case=name,n=n,seed=seed,res=res))
    return result
def report(rows):
    print('DEVELOPMENT',len(rows))
    for k in ('pilot','prior_tangent','blend','three'):print(k,np.mean([r['res'][k] for r in rows]))
    for mode in ('reuse','once','pure'):
        vals=[np.mean([r['res'][mode+str(t)] for r in rows]) for t in TAUS]
        print(mode,'best',TAUS[np.argmin(vals)],list(zip(TAUS,vals)))
if __name__=='__main__':sc.run(job,[(i,k) for i in range(6) for k in range(0,96,12)],'calibration.json',report)
