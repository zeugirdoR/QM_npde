"""Uniform-cost complete transfer graph at the same unnormalized loss step."""
import numpy as np,sys,json,time
from pathlib import Path
from roots import Grid
import truth,experiment as ex,sectors as st,uniform
from scipy.fft import fftn,ifftn
def fit(g,s,b,r=64):
    w=st.direction(s,b)
    z=w-(w@s)*s;h=np.linalg.norm(z)
    if h<1.e-13:return s*s,0.,0.
    shape=(g.B,)*g.d
    v,u=(ifftn(y.reshape(shape),norm='ortho') for y in [s,z/h])
    p=abs(v)**2
    corr=lambda f:ifftn(fftn(f)*fftn(p).conj())
    a=corr(p).real;b0=corr(abs(u)**2).real;c=corr(v.conj()*u)
    k=np.sqrt(1-np.sum(a*b0-(c*c).real))
    tau=.25*k*h
    q,cert=uniform.law(g,s,w,s,tau,r)
    return q,cert,float(tau)
def report(rows):
    for title,grp in [('suite',rows[:288]),('harmonics',rows[288:])]:
        print(title,len(grp),'estimated mean H',np.mean([r['res']['equal'] for r in grp]))
        bound=np.array([r['bound'] for r in grp])
        print('deterministic bound on mean, largest single',bound.mean(),bound.max())
        for k in ['root','old','blend','device']:print('approx equal minus',k,ex.interval(grp,'equal',k))
        print('effective normalized angle mean/max',np.mean([r['tau'] for r in grp]),max(r['tau'] for r in grp))
if __name__=='__main__':
    path=Path('equal.json')
    if '--read' in sys.argv:report(ex.read(path));sys.exit()
    prev=ex.read('fresh.json');rows=[];t=time.time()
    for name,d,b in ex.CASES:
        g=Grid(d,b);W=ex.weights(g) if name=='harmonics' else truth.continuous_weights(name,g)
        for row in prev:
            if row['case']!=name:continue
            n,seed=row['n'],row['seed']
            X=ex.two(g,n,seed) if name=='harmonics' else truth.data(name,g,n,seed)
            s,b0,_,_=st.pilots(g,X)
            q,w,tau=fit(g,s,b0)
            res={k:row['res'][k] for k in ['root','old','blend','device']}
            res['equal']=truth.assess(q,W)['H']
            rows.append(dict(case=name,n=n,seed=seed,bound=w,tau=tau,res=res))
        print(name,len(rows),round(time.time()-t,2),flush=True)
    report(rows)
    if '--save' in sys.argv:path.write_text(json.dumps(rows,separators=(',',':')))
    else:
        old=ex.read(path);assert len(old)==len(rows)
        for a,b in zip(old,rows):
            assert a['seed']==b['seed'] and abs(a['res']['equal']-b['res']['equal'])<1.e-10
