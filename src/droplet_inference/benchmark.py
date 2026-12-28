"""Repeated nested 5 x 3 cross-validation. Python, NumPy, SciPy and sklearn.
Use python benchmark.py to reproduce all four tasks and write results.json.
All models get the same outer and inner splits. Fitting includes scaling.
"""
import json
from pathlib import Path
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[name]='1'
import numpy as np
from sklearn.datasets import load_iris, load_wine, load_diabetes, load_breast_cancer
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from prediction import design, evaluate

SOURCES={'Iris':load_iris,'Wine':load_wine,'Wisconsin':load_breast_cancer,'Diabetes':load_diabetes}
KERNELS=('Droplet','Gaussian','Epanechnikov')
GRID=[(mix,h) for mix in (0.,.8) for h in (.08,.14,.20,.28,.4,.56,.8,1.13,1.6,2.26,3.2)]
METHODS={**{m:GRID for m in KERNELS}, 'Linear':[.001,.01,.1,1,10,100,1000],
         'kNN':[(k,w) for k in (3,5,9,15,25,45) for w in ('uniform','distance')],
         'Forest':[1,4,12]}

def predict_options(X,y,i,j,cls,opts,seed):
    cache={}
    for name,params in opts.items():
        for param in params:
            if name in KERNELS:
                mix,h=param
                if mix not in cache:
                    cache[mix]=design(X[i],y[i],X[j],cls,mix)
                pred,empty=evaluate(cache[mix],name,h)
                yield name,param,pred,int(empty.sum())
                continue
            if name=='Linear':
                est=LogisticRegression(C=param,max_iter=3000,tol=1e-8) if cls else Ridge(alpha=param)
            if name=='kNN':
                est=(KNeighborsClassifier if cls else KNeighborsRegressor)(
                     n_neighbors=param[0],weights=param[1])
            if name=='Forest':
                est=(RandomForestClassifier if cls else RandomForestRegressor)(
                     n_estimators=100,min_samples_leaf=param,random_state=seed,n_jobs=1)
            model=make_pipeline(StandardScaler(),est).fit(X[i],y[i])
            pred=model.predict_proba(X[j]) if cls else model.predict(X[j])
            yield name,param,pred,0

def run(name):
    cls=name!='Diabetes'
    X,y=SOURCES[name](return_X_y=True, **({} if cls else {'scaled':False}))
    target=np.eye(len(np.unique(y)))[y] if cls else y
    split=StratifiedKFold if cls else KFold
    records=[]
    for rep in range(3):
        outer=split(n_splits=5,shuffle=True,random_state=2601+rep)
        for fold,(train,test) in enumerate(outer.split(X,y)):
            seed=4500+10*rep+fold
            inner=split(n_splits=3,shuffle=True,random_state=seed)
            totals={m:{par:0. for par in ps} for m,ps in METHODS.items()}
            for a,b in inner.split(X[train],y[train]):
                i,j=train[a],train[b]
                for m,par,p,_ in predict_options(X,y,i,j,cls,METHODS,seed):
                    totals[m][par]+=float(np.sum((p-target[j])**2))
            best={m:[min(v,key=v.get)] for m,v in totals.items()}
            for m,par,p,zero in predict_options(X,y,train,test,cls,best,seed):
                sq=(p-target[test])**2
                records.append(dict(repeat=rep,fold=fold,model=m,n=len(test),param=par,
                                    fallback=zero,loss_sum=float(sq.sum())))
    return records

def summarize(name,records):
    print(name,'RMSE' if name=='Diabetes' else 'Brier (sum over classes)',flush=True)
    for m in METHODS:
        rows=[r for r in records if r['model']==m]
        a=sum(r['loss_sum'] for r in rows)/sum(r['n'] for r in rows)
        by_rep=[]
        for k in range(3):
            s=[r for r in rows if r['repeat']==k]
            b=sum(r['loss_sum'] for r in s)/sum(r['n'] for r in s)
            by_rep.append(round(np.sqrt(b) if name=='Diabetes' else b,6))
        print('%-14s %.6f'%(m,np.sqrt(a) if name=='Diabetes' else a),
              'fallback',sum(r['fallback'] for r in rows),'repeats',by_rep,flush=True)
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as pool:
        results=dict(zip(SOURCES,pool.map(run,SOURCES)))
    for name,records in results.items():
        summarize(name,records)
    Path('results.json').write_text(json.dumps(results,indent=2)+'\n')
