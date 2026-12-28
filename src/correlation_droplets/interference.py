"""Matched dephasing at the turnaround. Sum every offset branch exactly."""
import numpy as np, truth,study as sc, correlation as co, sectors as st
from roots import Grid
from experiment import dist
def split(P,tau=1.):
    v=P.state(tau,nspec=P.l);R=len(v);q=np.zeros(P.D)
    # Dephase all memory bits in computational basis. Each row is propagated
    # through the second pass. Process one joint state at a time.
    rest=P.specs(tau)[P.l:]
    for r in range(R):
        y=np.zeros_like(v);y[r]=v[r]
        for i,d,t in rest:co.apply(y,i,d,t)
        f=co.W(y);q+=np.einsum('rk,rk->k',f,f)
    assert abs(q.sum()-1.)<1.e-10
    for i,d,t in rest:co.apply(v,i,d,t)
    return co.read(v),q
def job(x):
    i,k=x;name,d,bits=truth.CASES[i];g=Grid(d,bits);W=truth.continuous_weights(name,g)
    out=[]
    for row in sc.read('holdout.json')[i*96+k:i*96+k+12]:
        X=truth.data(name,g,row['n'],row['seed']);s,b,*_=st.pilots(g,X);P=co.Plan(s,b)
        q,r=split(P);H=lambda v:truth.assess(v,W)['H']
        assert abs(H(q)-row['res']['reuse'])<1.e-10
        out.append(dict(case=name,n=row['n'],seed=row['seed'],res=dict(reuse=H(q),dephased=H(r),change=dist(q,r),gradient=row['res']['prior_tangent'])))
    return out
def report(rows):
    print(len(rows),'Mean H and paired intervals')
    for k in ('reuse','dephased','gradient'):print(k,np.mean([r['res'][k] for r in rows]))
    y=np.array([r['res']['change'] for r in rows])
    print('Mean, median, max movement, count >1e-12',y.mean(),np.median(y),y.max(),sum(y>1.e-12))
    print('coherent minus dephased',sc.interval(rows,'reuse','dephased'),sum(r['res']['reuse']<r['res']['dephased'] for r in rows))
    for name,*_ in truth.CASES:print(name,sc.interval([r for r in rows if r['case']==name],'reuse','dephased'))
if __name__=='__main__':sc.run(job,[(i,k) for i in range(6) for k in range(0,96,12)],'interference.json',report)
