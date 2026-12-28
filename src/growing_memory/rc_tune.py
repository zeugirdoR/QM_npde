"""Train on the previous development fixtures only and freeze before testing."""
import numpy as np,sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import signed as sg,twopop as tp,dynamic as dy,recombine as rc,study
T=(.25,.5,.75,1.,1.25,1.55,1.85,2.25,2.70,3.14)
# Fixed previous emitter. Grid contains both factorized and coupled reverse mixers.
P=[(.35,1.2,g,h) for g,h in product((0.,.075,-.075,.2,-.2,.35,-.35,.55,-.55,.78,-.78), (-2.8,-2.2,-1.65,-1.2,-.6,0.,.6,1.2,1.45,1.7,1.95,2.25,2.8))]
GRID=[(t,*a) for t in T for a in P]+[(0.,.35,1.2,0.,0.)]
def scores(row):
    g,X,W,folds=sg.data(row);truth=W.mean(0)
    inputs=[]
    for unit in folds:
        ax=tp.axis(unit,.93);b=tp.target(unit,0);F=dy.Frame(ax.r)
        V,S=dy.seed(ax,b,(*T,0.))
        inputs.append((F,V,S))
    result={k:[] for k in ('net','deph','scalar','filtered','return_only')}
    for j in range(len(T)+1):
        p=P if j<len(T) else P[:1]
        A,B=[rc.laws(F,V[j],S[j],p) for F,V,S in inputs]
        for k in result:result[k].extend(np.sqrt(np.maximum(0.,1.-np.sqrt((A[k]+B[k])*.5)@truth)))
    return result
def choose(db):
    out={}
    filt=dict(free=lambda t,b,d,g,h:True,net=lambda t,b,d,g,h:g!=0 and h!=0,
              identity=lambda t,b,d,g,h:g==0 and h==0,product=lambda t,b,d,g,h:g!=0 and h==0,
              echo=lambda t,b,d,g,h:g==b and h==d,reverse_only=lambda t,b,d,g,h:g==0 and h!=0,
              deph=lambda *x:True,scalar=lambda *x:True,filtered=lambda *x:True,return_only=lambda *x:True)
    for name,f in filt.items():
        y=db[name if name in db else 'net'].mean(0)
        a=np.where([f(*cfg) for cfg in GRID],y,np.inf);j=np.flatnonzero(a<=a.min()+1.e-13)[0]
        out[name]=GRID[j];print(name,GRID[j],a[j])
    return out
if __name__=='__main__':
    rows=study.read('development.json')[::6];assert len(rows)==96
    if '--read' in sys.argv:db=np.load('rc_dev.npz')
    else:
        with ProcessPoolExecutor(6) as pool:parts=list(pool.map(scores,rows))
        db={k:np.array([r[k] for r in parts]) for k in parts[0]}
    out=choose(db)
    if '--save' in sys.argv:
        np.savez_compressed('rc_dev.npz',**db);Path('rc_policy.json').write_text(json.dumps(out,indent=2))
    else:
        for k,v in out.items():assert list(v)==study.read('rc_policy.json')[k]
        for k in db:np.testing.assert_allclose(db[k],np.load('rc_dev.npz')[k],rtol=0,atol=1.e-9)
