"""Independent development calibration. All decisions are frozen before testing."""
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys,json,time
import numpy as np
import twopop as tp, signed as s,study
X=(0.,.60,.80,.93,.99)
R=(.01,.5,8.,128.)
T=(.025,.075,.2,.5,1.,1.55)
P=list(product((0,1),R,T,(0.,.05,.25,1.),(1,)))+[(0,.5,0.,0.,1)]
P+=list(product((0,1),R,(.2,.5,1.,1.55),(0.,.25),(4,)))
C=list(product((0,1),R,(*T,2.5,5.,10.),(0.,),(1,)))+[(0,.5,0.,0.,1)]
S=list(product((0,1),R,(.025,.075,.15,.3,.5),(0.,),(1,)))+[(0,.5,0.,0.,1)]
GRID={name:[(x,*p) for x in X for p in grid] for name,grid in zip(('net','deph','root','spectral'),(P,P,C,S))}
def calc(v,x):
    a=tp.axis(v,x);B=np.array([tp.target(v,k) for k in (0,1)])
    k,*par=np.array(P).T
    net,deph=tp.run(a,B[k.astype(int)],np.array(par).T)
    k,r,t,_,_=np.array(C).T
    root=tp.classical(a,B[k.astype(int)],r,t)
    spec=np.array([tp.spectral(a,B[k],r,t)[0] for k,r,t,_,_ in S])
    return dict(net=net,deph=deph,root=root,spectral=spec)
def scores(row):
    g,Xb,W,folds=s.data(row);w=W.mean(0)
    ret={k:[] for k in GRID}
    for x in X:
        A,B=(calc(f,x) for f in folds)
        for k in ret:ret[k].extend(np.sqrt(np.maximum(0.,1.-np.sqrt((A[k]+B[k])*.5)@w)))
    return ret
def select(db,idx):
    cfg={}
    filters=dict(empirical=lambda k,t,g,l:k==0,smoothed=lambda k,t,g,l:k==1,
        zero=lambda k,t,g,l:t==0,exchange=lambda k,t,g,l:g==0,pair=lambda k,t,g,l:g>0,
        equal=lambda k,t,g,l:g==1,repeat=lambda k,t,g,l:l>1 and g>0)
    for key in list(db)+list(filters):
        typ=key if key in db else 'net';score=db[typ][idx].mean(0)
        if key in filters:score=np.where([filters[key](k,t,g,l) for x,k,r,t,g,l in GRID[typ]],score,np.inf)
        j=np.flatnonzero(score<=score.min()+1.e-13)[0]
        cfg[key]=GRID[typ][j];print(key,cfg[key],score[j])
    return cfg
if __name__=='__main__':
    dev=study.read('development.json')[::6];assert len(dev)==96
    if '--read' in sys.argv:db=np.load('tp_dev.npz')
    else:
        with ProcessPoolExecutor(6) as pool:parts=list(pool.map(scores,dev))
        db={k:np.array([r[k] for r in parts]) for k in parts[0]}
    cfg={}
    for n in (0,4096,65536):
        print('n',n);cfg[str(n)]=select(db,[i for i,r in enumerate(dev) if n==0 or r['n']==n])
    if '--save' in sys.argv:
        np.savez_compressed('tp_dev.npz',**db);Path('tp_policy.json').write_text(json.dumps(cfg,indent=2))
    else:
        ref=np.load('tp_dev.npz')
        for k in db:np.testing.assert_allclose(db[k],ref[k],atol=1.e-9,rtol=0.)
        assert all(list(z)==study.read('tp_policy.json')['0'][k] for k,z in cfg['0'].items())
