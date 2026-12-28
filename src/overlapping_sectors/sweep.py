"""Sensitivity to interaction strength and number of occupied sectors on the two main sets."""
import numpy as np,json,sys,time
from pathlib import Path
import sectors as st,truth,experiment as ex
from roots import Grid
STEPS=(1/16,1/8,1/4,1/2,1.,2.)
def row(g,W,ref):
    X=truth.data(ref['case'],g,ref['n'],ref['seed'])
    s,b,_,_=st.pilots(g,X);f=st.learn(g,s,b).build(s)
    ans={};tails=[]
    for t in STEPS:
        A,B=f.factors(t)
        ans['circuit'+str(t)]=truth.assess(st.fold(g,A,B),W)['H']
        ans['blend'+str(t)]=truth.assess(st.norm2((1-t)*s+t*b),W)['H']
        tails.append(max(0.,float(1-np.linalg.norm(B[:,0]@A)**2)))
    assert abs(ans['circuit0.25']-ref['res']['device'])<1.e-10
    assert abs(ans['blend0.25']-ref['res']['blend'])<1.e-10
    return dict(seed=ref['seed'],n=ref['n'],case=ref['case'],res=ans,tails=tails)
def report(groups):
    for name,rows in zip(['matched','fresh'],groups):
        print(name,'strength, mean H for circuit and classical blend, mean second-arm nonzero probability, paired interval for circuit minus blend')
        for i,t in enumerate(STEPS):
            x,y=['circuit'+str(t),'blend'+str(t)]
            print(t,*[round(np.mean([r['res'][k] for r in rows]),9) for k in [x,y]],np.mean([r['tails'][i] for r in rows]),ex.interval(rows,x,y))
    def getbest(rows,k):return min([k+str(t) for t in STEPS],key=lambda key:np.mean([r['res'][key] for r in rows]))
    keys=[getbest(groups[0],k) for k in ['circuit','blend']]
    print('Exploratory matched-set minima and difference on fresh rows',keys,ex.interval(groups[1],*keys))
if __name__=='__main__':
    path=Path('sweep.json')
    if '--read' in sys.argv:report(ex.read(path));sys.exit()
    src=[ex.read(k+'.json')[:288] for k in ['matched','fresh']];out=[[],[]];t0=time.time()
    for c,d,v in truth.CASES:
        g=Grid(d,v);W=truth.continuous_weights(c,g)
        for data,rows in zip(src,out):
            for r in data:
                if r['case']==c:rows.append(row(g,W,r))
        print(c,len(out[0]),round(time.time()-t0,2),flush=True)
    report(out)
    if '--save' in sys.argv:path.write_text(json.dumps(out,separators=(',',':')))
    else:
        for r,s in zip(sum(out,[]),sum(ex.read(path),[])):
            assert r['seed']==s['seed'] and max(abs(v-s['res'][k]) for k,v in r['res'].items())<1.e-9
