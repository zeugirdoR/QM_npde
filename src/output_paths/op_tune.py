"""Choose the mixing angle using previously separate development observations."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np,json,sys
import op,study,signed as sg, memory as hm, trials
GRID=np.unique(np.r_[np.arange(-64,64)*np.pi/64,np.arange(-16,17)*.005,[-.35,.35]])
KINDS=('net','twirl','history','pinch')
def folds_for(row,folds):
    name=row['case'];_,d,b=next(y for y in trials.CASES if y[0]==name)
    g=sg.Grid(d,b);X,W=trials.sample(name,g,row['n'],row['seed'])
    return g,X,W,sg.split(g,X,folds=folds)
def tune(row):
    out=[]
    for count in (8,2):
        g,X,W,folds=folds_for(row,count);truth=W.mean(0)
        data=[hm.history(v,op.P) for v in folds]
        polys={k:np.mean([op.poly(v,k) for v in data],0) for k in ('net','history','pinch')}
        polys['twirl']=polys['net']
        out.append([np.sqrt(np.maximum(0.,1.-np.sqrt(op.evaluate(polys[k],GRID,k=='twirl'))@truth)) for k in KINDS])
    return out
def select(data):
    p={}
    for i,count in enumerate([8,2]):
        for j,k in enumerate(KINDS):
            v=data[:,i,j].mean(0)
            ix=min(np.flatnonzero(v<=v.min()+1.e-13),key=lambda x: (abs(GRID[x]),-GRID[x]))
            print(count,k,len(v),GRID[ix],v[ix], 'zero',v[GRID==0][0])
            p[k+('2' if count==2 else '')]=float(GRID[ix])
    return p
if __name__=='__main__':
    fixtures=study.read('development.json')[::6];assert len(fixtures)==96
    if '--read' in sys.argv:data=np.load('op_dev.npz')['data']
    else:
        with ProcessPoolExecutor(10) as p:data=np.array(list(p.map(tune,fixtures)))
    cfg=select(data)
    if '--save' in sys.argv:
        Path('op_policy.json').write_text(json.dumps(cfg,indent=2));np.savez_compressed('op_dev.npz',data=data,angles=GRID)
    else:
        assert cfg==study.read('op_policy.json')
        np.testing.assert_allclose(data,np.load('op_dev.npz')['data'],atol=1.e-9,rtol=0)
