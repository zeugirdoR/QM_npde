"""Independent replication of settings picked on earlier observations."""
from pathlib import Path
import numpy as np,json,time,sys
from concurrent.futures import ProcessPoolExecutor
import bench as e,live as l,truth,sectors as st
from roots import Grid
def tangent(g,s,b,t=.375):
    # Initial zero-column velocity for the pure projector score. J_s e0=-s.
    ss=st.translations(g,s);bb=st.translations(g,b)
    c=ss@s;d=bb@s;w=np.r_[1.,np.full(2*g.d,-1/(2*g.d))]
    k=(s@b)*((w*c**3)@bb-(w*d*c**2)@ss)
    return st.norm2(s+t*k)
def run(job):
    i,n,k=job;case,d,b=truth.CASES[i];g=Grid(d,b)
    W=truth.continuous_weights(case,g)
    out=[]
    for j in range(k,k+12):
        seed=712940261+700000*i+n+113*j
        X=truth.data(case,g,n,seed);s,u,_,_=st.pilots(g,X);v=l.norm(u)
        q=l.law(g,s,v,eta=.25)
        p=dict(live=q,blend=st.norm2(.75*s+.25*u),frozen=l.law(g,s,v,eta=.1875,frozen=True),
               frozen_same=l.law(g,s,v,eta=.25,frozen=True),tangent=tangent(g,s,v))
        H=lambda y:truth.assess(y,W)['H']
        res={lab:H(y) for lab,y in p.items()}
        rng=np.random.default_rng(seed+321862)
        for ratio in (32768,131072):
            L=g.M*ratio
            res['shot'+str(ratio)]=np.mean([H(rng.multinomial(L,q)/L) for _ in range(6)])
        out.append(dict(seed=seed,n=n,case=case,res=res))
    return out
def summary(rows):
    for key in rows[0]['res']:
        print(key,'mean %.10f'%np.mean([r['res'][key] for r in rows]),'minus blend',e.interval(rows,key,'blend'))
    for key in ['frozen','frozen_same','tangent']:
        for method in ['live','shot32768','shot131072']:
            print(method,'minus',key,e.interval(rows,method,key))
    for name,d,b in truth.CASES:
        sub=[r for r in rows if r['case']==name]
        print(name,'live minus blend',e.interval(sub,'live','blend'))
if __name__=='__main__':
    path=Path('replication.json')
    if '--read' in sys.argv:summary(e.read(path));sys.exit()
    rows=[];t0=time.perf_counter()
    jobs=[(i,n,k) for i in range(6) for n in truth.SIZES for k in range(0,48,12)]
    with ProcessPoolExecutor(max_workers=7) as pool:
        for part in pool.map(run,jobs):
            rows+=part
            if len(rows)%96==0:print(part[0]['case'],len(rows),time.perf_counter()-t0,flush=True)
    assert len(set(r['seed'] for r in rows+e.read('new.json')+e.read('repeat.json')))==1248
    summary(rows)
    if '--save' in sys.argv:path.write_text(json.dumps(rows,separators=(',',':')))
    else:
        for a,b in zip(rows,e.read(path)):
            assert a['seed']==b['seed'] and max(abs(v-b['res'][k]) for k,v in a['res'].items())<1.e-9
