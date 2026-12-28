"""Select one global protection level on the previous benchmark only."""
import numpy as np,study as sc,truth,echo as e
from roots import Grid
LEVELS=(.5,.625,.75,.875,1.,1.25,1.5)
def job(i):
    name,d,bits=truth.CASES[i];g=Grid(d,bits);W=truth.continuous_weights(name,g)
    rows=sc.read('holdout.json')[i*96:i*96+96];out=[]
    for r in rows:
        n=r['n'];X=truth.data(name,g,n,r['seed'])
        emp,pilot,grad,blend,s,v=e.inputs(g,X)
        H=lambda q:truth.assess(q,W)['H']
        assert abs(H(grad)-r['res']['prior_tangent'])<1.e-10
        res=dict(raw=H(emp),pilot=H(pilot),grad=H(grad),blend=H(blend))
        for a in LEVELS:
            sh=e.shifts_of(emp,n,a);z=str(a)
            res['dim'+z]=len(sh)
            for key,p in [('raw',emp),('pilot',pilot),('grad',grad)]:
                res[key+z]=H(e.mix(p,sh))
                res[key+'d'+z]=H(e.mix(p,sh,.25))
        out.append(dict(seed=r['seed'],case=name,n=n,res=res))
    return out
def report(rows):
    def avg(k,z=rows):return np.mean([r['res'][k] for r in z])
    print('levels',LEVELS)
    for key in ['raw','pilot','grad','blend']:print(key,avg(key))
    for key in ['raw','rawd','pilot','pilotd','grad','gradd','dim']:
        vals=[avg(key+str(a)) for a in LEVELS];print(key,LEVELS[np.argmin(vals)],np.round(vals,8))
    for name,*_ in truth.CASES:
        z=[r for r in rows if r['case']==name]
        print(name,'nSh',np.round([avg('dim'+str(a),z) for a in LEVELS],2),'delta×1e6',np.round([1.e6*(avg('grad'+str(a),z)-avg('grad',z)) for a in LEVELS],2))
if __name__=='__main__':sc.run(job,range(6),'dev.json',report)
