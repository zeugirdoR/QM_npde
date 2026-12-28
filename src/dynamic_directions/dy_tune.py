"""Calibrate only on independent development rows. Preserve the previous pilot and weight rule."""
import numpy as np,sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
import signed as sg,twopop as tp,dynamic as dy,study
T=(.25,.5,.75,1.,1.25,1.55,1.85,2.25,2.70,3.14)
B=(.025,.10,.20,.35,.55,.7853981633974483)
DEL=(-.75,-.30,0.,.30,.75,1.20,1.40,1.65,2.10)
P=[(0.,0.,0)]+list(product(B,DEL,(0,3)))
GRID=[(t,*a) for t in T for a in P]+[(0.,0.,0.,0)]
@lru_cache(None)
def batch(m):
    b,d,L=np.array(P).T
    return dy.paths(m,b,d,np.where(L==0,m,np.minimum(m,L)))
def scores(row):
    g,X,W,folds=sg.data(row);truth=W.mean(0)
    inputs=[]
    for unit in folds:
        ax=tp.axis(unit,.93);b=tp.target(unit,0);F=dy.Frame(ax.r)
        V,S=dy.seed(ax,b,(*T,0.))
        inputs.append((F,V,S))
    result={k:[] for k in ('net','deph','residual','simple','damp','flat')}
    for j in range(len(T)+1):
        xi=batch(g.m) if j<len(T) else batch(g.m)[:1]
        A,Bb=[dy.laws(F,V[j],S[j],xi,extra=True) for F,V,S in inputs]
        for k in result:result[k].extend(np.sqrt(np.maximum(0.,1.-np.sqrt((A[k]+Bb[k])*.5)@truth)))
    return result
def choose(db):
    out={}
    filt=dict(free=lambda t,b,d,l:True,net=lambda t,b,d,l:b>0 and d!=0,no_growth=lambda t,b,d,l:b==0,
              full=lambda t,b,d,l:b>0 and d!=0 and l==0,independent=lambda t,b,d,l:b>0 and d==0,
              strong=lambda t,b,d,l:b>=.35 and d!=0 and l==0,
              deph=lambda t,b,d,l:True,residual=lambda t,b,d,l:True,
              simple=lambda t,b,d,l:True,damp=lambda t,b,d,l:True,flat=lambda t,b,d,l:True)
    for name,f in filt.items():
        y=db[name if name in db else 'net'].mean(0)
        a=np.where([f(*cfg) for cfg in GRID],y,np.inf);j=np.flatnonzero(a<=a.min()+1.e-13)[0]
        out[name]=GRID[j];print(name,GRID[j],a[j])
    return out
if __name__=='__main__':
    rows=study.read('development.json')[::6];assert len(rows)==96
    if '--read' in sys.argv:db=np.load('dy_dev.npz')
    else:
        with ProcessPoolExecutor(6) as pool:parts=list(pool.map(scores,rows))
        db={k:np.array([r[k] for r in parts]) for k in parts[0]}
    out=choose(db)
    if '--save' in sys.argv:
        np.savez_compressed('dy_dev.npz',**db);Path('dy_policy.json').write_text(json.dumps(out,indent=2))
    else:
        for k,v in out.items():assert list(v)==study.read('dy_policy.json')[k]
        for k in db:np.testing.assert_allclose(db[k],np.load('dy_dev.npz')[k],rtol=0,atol=1.e-9)
