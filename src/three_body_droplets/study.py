"""Paired sector experiments on a previously tested suite and disjoint observations."""
from pathlib import Path
import numpy as np,sys,json,time
from scipy.stats import t
import sectors as st,model as m,truth
from roots import Grid
def interval(rows,key,base):
    groups={}
    for r in rows:groups.setdefault((r['case'],r['n']),[]).append(r['res'][key]-r['res'][base])
    x=np.array(list(groups.values()));u=x.var(axis=1,ddof=1)/x.shape[1]
    if not np.any(u):return np.repeat(x.mean(),3)
    se=np.sqrt(u.sum())/len(u);df=u.sum()**2/np.sum(u*u/(x.shape[1]-1));h=t.ppf(.975,df)*se
    return np.array([x.mean(),x.mean()-h,x.mean()+h])
def tangent(g,s,b,t=.375):
    # Initial zero-column velocity for the pure projector score. J_s e0=-s.
    ss=st.translations(g,s);bb=st.translations(g,b)
    c=ss@s;d=bb@s;w=np.r_[1.,np.full(2*g.d,-1/(2*g.d))]
    k=(s@b)*((w*c**3)@bb-(w*d*c**2)@ss)
    return st.norm2(s+t*k)
from concurrent.futures import ProcessPoolExecutor
import triad as tr, live as l
def read(path):return json.loads(Path(path).read_text())
def precompute(g,X):
    s,b,_,_=st.pilots(g,X)
    v=l.norm(b);C=tr.Circuit(g,s,v).compress()
    return C,b
def fixed(C,b):
    s=C.s;g=C.g
    return dict(pilot=s*s,blend=st.norm2(.75*s+.25*b),prior_tangent=tangent(g,s,C.b),
                prior_frozen=l.law(g,s,C.b,eta=.1875,frozen=True))
STEPS=(.125,.25,.375,.5,.625,.75,1.)
def dev_job(job):
    i,k=job;name,d,bits=truth.CASES[i]
    g=Grid(d,bits);W=truth.continuous_weights(name,g)
    ref=read('replication.json')[96*i+k:96*i+k+16]
    out=[]
    for row in ref:
        n,seed=row['n'],row['seed'];X=truth.data(name,g,n,seed)
        C,b=precompute(g,X);H=lambda q:truth.assess(q,W)['H']
        methods={k:H(v) for k,v in fixed(C,b).items()}
        for key,prior in [('blend','blend'),('prior_tangent','tangent'),('prior_frozen','frozen')]:
            assert abs(methods[key]-row['res'][prior])<1.e-10
        methods['prior_live']=row['res']['live']
        for tau in STEPS:
            methods['three'+str(tau)]=H(C.law(tau))
            methods['linear'+str(tau)]=H(C.gradient(tau))
            methods['local'+str(tau)]=H(C.exact_local(tau))
            methods['blend'+str(tau)]=H(st.norm2((1-tau)*C.s+tau*b))
            methods['oldgrad'+str(tau)]=H(tangent(g,C.s,C.b,tau))
        out.append(dict(seed=seed,case=name,n=n,res=methods))
    return out
def best(rows,key):
    return min(STEPS,key=lambda t:np.mean([r['res'][key+str(t)] for r in rows]))
def dev_report(rows):
    print('Development sample size',len(rows),'steps',STEPS)
    for key in ['pilot','blend','prior_tangent','prior_frozen','prior_live']:
        print(key,'%.10f'%np.mean([r['res'][key] for r in rows]))
    for key in ['three','linear','local','blend','oldgrad']:
        print(key,'best',best(rows,key),'means',np.round([np.mean([r['res'][key+str(t)] for r in rows]) for t in STEPS],10))
    winner='three'+str(best(rows,'three'))
    for k in ['linear','local','blend','oldgrad']:
        name=k+str(best(rows,k));print(winner,'minus',name,interval(rows,winner,name))
def run(f,jobs,path,report):
    if '--read' in sys.argv:report(read(path));return
    t0=time.perf_counter();rows=[]
    with ProcessPoolExecutor(max_workers=7) as pool:
        for part in pool.map(f,jobs):
            rows+=part
            if len(rows)%96==0:print(part[-1]['case'],len(rows),round(time.perf_counter()-t0,2),flush=True)
    report(rows)
    if '--save' in sys.argv:Path(path).write_text(json.dumps(rows,separators=(',',':')))
    else:
        orig=read(path);assert len(orig)==len(rows)
        for x,y in zip(rows,orig):
            assert x['seed']==y['seed'] and max(abs(v-y['res'][k]) for k,v in x['res'].items())<1.e-9
if __name__=='__main__':
    run(dev_job,[(i,k) for i in range(6) for k in range(0,96,16)],'dev.json',dev_report)
