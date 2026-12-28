"""Development only. Fit all schedules before generating evaluation observations."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np,sys,json
from pathlib import Path
import excitation as ex,study,trials
def signed(p):return p+[-v for v in p if v>0]
EX=signed([0.,.025,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.7,.8,.9,1.,1.2,1.4,1.6,2.,2.5,3.,4.,5.,6.])
SC=signed([0.,.01,.025,.05,.1,.15,.2,.25,.3,.4,.5,.6,.8,1.,1.25,1.5,2.,3.,4.,6.,9.,12.])
FIX=signed([.00025,.0005,.001,.002,.004,.008,.016,.032,.06,.125,.22,.35,.55,.785])
ROT=[('scale',A,B) for A in SC for B in EX]+[('fixed',A,B) for A in FIX for B in EX]
DIRECTION=[(float(w),l) for w in np.arange(-20,49)/20 for l in (0.,.01,.025,.05,.1,.15,.2,.3,.5,.75,1.,1.5,2.,4.,8.)]
GRIDS={'pinch':ROT,'net':ROT,'deph':ROT,'prod':ROT,'exchange':ROT[:len(EX)],'plain':DIRECTION,'ray':[(w,l) for w,l in DIRECTION if l==0],'create': [p for p in ROT if p[2]==0]}
def data(r):
    name=r['case'];_,d,b=next(z for z in trials.CASES if z[0]==name)
    X,W=trials.sample(name,ex.Grid(d,b),r['n'],r['seed'])
    return ex.fit(X,b),W.mean(0)
def score(row):
    fit,w=data(row);alpha=fit.alpha
    S=ex.terms(fit.basis)
    def loss(x):
        out=[]
        for i in range(0,len(x),192):
            q=S[0]+x[i:i+192]@S[1:]
            assert np.min(q)>-1e-11
            out.append(np.sqrt(np.maximum(0.,1.-np.sqrt(np.maximum(0.,q))@w)))
        return np.concatenate(out)
    a,b=np.array([ex.schedule(alpha,p) for p in ROT]).T
    x,v=ex.exact(alpha,a,b)
    net=loss(x)
    plain=loss(ex.classical(alpha,*np.array(DIRECTION).T))
    deph=ex.local(alpha,a,b,True)
    return dict(pinch=loss(deph*[0.,1.]),net=net,deph=loss(deph),prod=loss(ex.local(alpha,a,b)),
        exchange=net[:len(EX)],plain=plain,ray=plain[::15],create=net[::len(EX)])
def select(scores,idx):
    cfg={}
    for k,grid in GRIDS.items():
        means=scores[k][idx].mean(0)
        j=np.flatnonzero(means<means.min()+1e-13)[0];cfg[k]=grid[j]
        print(k,len(grid),cfg[k],'%.11f'%means[j],flush=True)
    return cfg
def main():
    dev=study.read('development.json')[::6];assert len(dev)==96
    if '--read' in sys.argv:db=np.load('pair_dev.npz')
    else:
        with ProcessPoolExecutor(6) as pool:out=list(pool.map(score,dev))
        db={k:np.stack([r[k] for r in out]) for k in GRIDS}
    cfg={}
    for n in (0,4096,65536):
        print('n',n);cfg[str(n)]=select(db,[i for i,r in enumerate(dev) if n==0 or r['n']==n])
    if '--save' in sys.argv:
        np.savez_compressed('pair_dev.npz',**db)
        Path('pair_policy.json').write_text(json.dumps(cfg,indent=2))
    else:
        ref=np.load('pair_dev.npz');p0=study.read('pair_policy.json')
        for k in GRIDS:
            np.testing.assert_allclose(db[k],ref[k],rtol=0.,atol=1e-9)
            assert list(cfg['0'][k])==p0['0'][k]
if __name__=='__main__':main()
