"""96 development datasets, grid choices fixed before the new evaluation draws."""
import numpy as np,json,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import readable as rd,study,trials
T=(0.,.05,.25,1.,4.)
A=(0.,.05,.125,.25,.4,.6,.85,1.15,1.5,2.,2.75,3.5,5.,7.)
A=list(A)+[-v for v in A if v]
GRID=[(t,a,b) for t in T for a in A for b in A]
BASE=[(a,b) for a in A for b in A]
SHR=[(float(a),float(b)) for a in np.arange(0.,1.01,.05) for b in np.arange(0.,1.01,.05)]
def data(r):
    name=r['case'];_,d,b=next(z for z in trials.CASES if z[0]==name)
    X,W=trials.sample(name,rd.Grid(d,b),r['n'],r['seed'])
    return rd.fit(X,b),W.mean(0)
def scores(r):
    f,w=data(r)
    a,b=np.array(BASE).T/(f.n-1)
    def loss(q):return np.sqrt(np.maximum(0.,1.-np.sqrt(q)@w))
    def calc(z):
        h=[]
        for i in range(0,len(z),180):h.extend(loss(f.via_map(z[i:i+180])))
        return np.array(h)
    ret={key:[] for key in ('net','deph','prod','single')}
    for t in T:
        alpha=f.alpha(t);m=rd.dense(alpha,a,b)[0]
        ret['net'].extend(calc(m))
        ret['single'].extend(calc(rd.join(m[:,:f.n])))
        for k in ['deph','prod']:
            ret[k].extend(calc(rd.join(rd.singles(alpha,a,b,k))))
    # Classical amplitude gains on the same modes, interpolating by block reliability.
    gains=np.array([np.linspace(u,v,f.n) for u,v in SHR])
    q=(f.R[0]+gains@f.R[1:])**2;q/=q.sum(1,keepdims=True)
    ret['shrink']=loss(q)
    return ret
def select(db,idx):
    cfg={}
    for key in ('net','single','deph','prod','shrink','exchange','create','initial','input'):
        grid=SHR if key=='shrink' else GRID
        s=db[key if key in db else 'net'][idx].mean(0)
        if key in ('exchange','create','initial','input'):
            if key=='exchange':use=[p[1]==0 for p in grid]
            if key=='create':use=[p[2]==0 for p in grid]
            if key=='initial':use=[p[1]==p[2]==0 for p in grid]
            if key=='input':use=[p[0]>0 for p in grid]
            s=np.where(use,s,np.inf)
        j=np.flatnonzero(s<=s.min()+1e-13)[0];cfg[key]=grid[j]
        print(key,cfg[key],s[j])
    return cfg
def main():
    dev=study.read('development.json')[::6];assert len(dev)==96
    if '--read' in sys.argv:db=np.load('read_dev.npz')
    else:
        with ProcessPoolExecutor(6) as pool:parts=list(pool.map(scores,dev))
        db={k:np.array([r[k] for r in parts]) for k in parts[0]}
    cfg={}
    for n in (0,4096,65536):
        print('n',n);cfg[str(n)]=select(db,[i for i,r in enumerate(dev) if n==0 or r['n']==n])
    if '--save' in sys.argv:
        np.savez_compressed('read_dev.npz',**db)
        Path('read_policy.json').write_text(json.dumps(cfg,indent=2))
    else:
        ref=np.load('read_dev.npz')
        for k in db:np.testing.assert_allclose(db[k],ref[k],atol=1e-9,rtol=0.)
        assert all(list(z)==study.read('read_policy.json')['0'][k] for k,z in cfg['0'].items())
if __name__=='__main__':main()
