"""Select a single setting per method on the reused suite, then evaluate on untouched rows."""
from pathlib import Path
import json,numpy as np,sys,time
from concurrent.futures import ProcessPoolExecutor
import bench as e,live as l,truth,sectors as st
from roots import Grid
STEPS=(.125,.25,.375,.5)
NAMES=('live','frozen','blend')
def batch(task):
    name,d,b,i=task
    g=Grid(d,b);W=truth.continuous_weights(name,g)
    inp=[e.read(k+'.json')[:288] for k in ('repeat','new')]
    def evalset(rows):
        out=[]
        for ref in rows:
            case,N,seed=ref['case'],ref['n'],ref['seed']
            X=truth.data(case,g,N,seed);s,b0,_,_=st.pilots(g,X);v=l.norm(b0)
            res={}
            for eta in STEPS:
                for label in NAMES:
                    if eta==.25:value=ref['res'][label]
                    else:
                        if label=='blend':q=st.norm2((1-eta)*s+eta*b0)
                        else:q=l.law(g,s,v,eta=eta/2,frozen=label=='frozen')
                        value=truth.assess(q,W)['H']
                    res[label+str(eta)]=value
            out.append(dict(seed=seed,case=case,n=N,res=res))
        return out
    return [evalset([r for r in rows if r['case']==name][i:i+8]) for rows in inp]
def summary(groups):
    for n,rows in zip(['reused','fresh'],groups):
        print(n,'steps',STEPS)
        for k in NAMES:
            print(k,np.round([np.mean([r['res'][k+str(x)] for r in rows]) for x in STEPS],10))
    keys=[min([k+str(x) for x in STEPS],key=lambda key:np.mean([r['res'][key] for r in groups[0]])) for k in NAMES]
    print('Exploratory choices on reused rows',keys)
    for k in keys[1:]:print('fresh',keys[0],'minus',k,e.interval(groups[1],keys[0],k))
if __name__=='__main__':
    path=Path('sensitivity.json')
    if '--read' in sys.argv:summary(e.read(path));sys.exit()
    out=[[],[]];start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=7) as pool:
        for u,v in pool.map(batch,[(name,d,k,i) for name,d,k in truth.CASES for i in range(0,48,8)]):
            out[0]+=u;out[1]+=v
            if len(out[0])%48==0:print(u[0]['case'],len(out[0]),time.perf_counter()-start,flush=True)
    summary(out)
    if '--save' in sys.argv:path.write_text(json.dumps(out,separators=(',',':')))
    else:
        for group,orig in zip(out,e.read(path)):
            for x,y in zip(group,orig):
                assert x['seed']==y['seed'] and max(abs(x['res'][k]-v) for k,v in y['res'].items())<1.e-9
