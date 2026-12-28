"""Check a second criterion for retaining real signals whose raw count was weak."""
import numpy as np,study as sc,truth,echo as e
from roots import Grid,fwht
GRID=(.25,.375,.5,.625,1.,2.)
def job(i):
    name,d,bits=truth.CASES[i];g=Grid(d,bits);W=truth.continuous_weights(name,g)
    rows=sc.read('holdout.json')[i*96:i*96+96];out=[]
    for r in rows:
        n=r['n'];X=truth.data(name,g,n,r['seed'])
        emp,pilot,grad,blend,s,v=e.inputs(g,X);t=e.cutoff(g.M,n)
        H=lambda q:truth.assess(q,W)['H']
        res=dict(grad=H(grad))
        a=abs(fwht(emp));b=abs(fwht(grad))
        for L in (.75,.875,1.):
            for nu in GRID:
                sh=e.kernel(np.flatnonzero((a>L*t)|(b>nu*t)),g.m);z=str((L,nu))
                res['dim'+z]=len(sh)
                res['echo'+z]=H(e.mix(grad,sh))
                res['deph'+z]=H(e.mix(grad,sh,.25))
        out.append(dict(seed=r['seed'],case=name,n=n,res=res))
    return out
def report(rows):
    def avg(k,z=rows):return np.mean([r['res'][k] for r in z])
    scores={}
    for L in (.75,.875,1.):
        for nu in GRID:
            key=str((L,nu));co=avg('echo'+key);d=avg('deph'+key);scores[key]=co
            print(key,'coh',round(co,9),'deph',round(d,9),'#shifts',round(avg('dim'+key),3))
    k=min(scores,key=scores.get);print('selected',k)
    for name,*_ in truth.CASES:
        z=[r for r in rows if r['case']==name]
        print(name,avg('dim'+k,z),'delta against gradient ×1e6',round((avg('echo'+k,z)-avg('grad',z))*1.e6,4))
if __name__=='__main__':sc.run(job,range(6),'guard.json',report)
