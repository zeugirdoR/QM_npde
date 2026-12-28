"""All candidates use only development records. No test data used for tuning."""
import numpy as np,sys,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import network as nw,truth,study
A=[0.,.1,.2,.35,.5,.65,.8,1.,1.2,1.4,1.6,1.9,2.2,2.6,np.pi,3.5,4.,4.7,5.5,2*np.pi]
ROT=[(a,b) for a in A for b in A+[-v for v in A[1:]] if a or b>=0]
POS=[(a,b) for a in A for b in A]
BARY=[(i/20,j/20) for i in range(21) for j in range(21-i)]
SHRINK=[(i/20,j/20) for i in range(21) for j in range(21)]
GRID=dict(net=ROT,deph=POS,phase=ROT,root=BARY,pool=BARY,dual=SHRINK)
def scores(r):
    name=r['case'];_,d,b=next(v for v in truth.CASES if v[0]==name)
    g=nw.Grid(d,b);X=truth.data(name,g,r['n'],r['seed'])
    N,plan=nw.from_source(g,nw.turns.source(g,X));w=np.load('weights_'+name+'.npy').mean(0)
    H=lambda q:np.sqrt(np.maximum(0.,1.-np.sqrt(np.maximum(0.,q))@w))
    pairs=np.tile(np.array(ROT)/d,(1,d))
    C=nw.gram_update(N.G,pairs).real;i,j=np.triu_indices(len(N.X))
    q=nw.law((C[:,i,j]*(1.+(i!=j)))@(N.X[i]*N.X[j]))
    ret=dict(net=H(q));del q
    ret['deph']=H(nw.random_weights(np.tile(np.array(POS)/d,(1,d)))@(N.X**2))
    z=nw.phase_coeff(N.G,pairs)
    ret['phase']=H((z.real@N.X)**2+(z.imag@N.X)**2)
    weights=nw.baryweights(d,*np.array(BARY).T)
    ret['root']=H(nw.normalize(weights@N.X)**2)
    ret['pool']=H(weights@(N.X**2))
    a,t=np.array(SHRINK).T
    v=plan.P(plan.s)
    ret['dual']=H(nw.normalize(np.array([np.ones(len(a)), -a,-t,a*t]).T@np.stack([plan.s,v,plan.Q(plan.s),plan.Q(v)]))**2)
    for key,f in zip(GRID,[N.coherent,N.dephased,N.phase,N.pool,lambda a,b:N.pool(a,b,False),plan.shrink]):
        k=97;assert abs(ret[key][k]-H(f(*GRID[key][k])))<1.e-9
    return ret
def main():
    dev=study.read('development.json')[::6];assert len(dev)==96
    if '--read' in sys.argv:saved=np.load('net_calibration.npz')
    else:
        with ProcessPoolExecutor(max_workers=6) as pool:out=list(pool.map(scores,dev))
        saved={k:np.stack([r[k] for r in out]) for k in GRID}
    cfg={}
    for n in (0,*truth.SIZES):
        cfg[str(n)]={}
        idx=[i for i,r in enumerate(dev) if n==0 or r['n']==n]
        for k,grid in GRID.items():
            means=saved[k][idx].mean(0);j=int(np.argmin(means));cfg[str(n)][k]=grid[j]
            print(n,k,len(grid),grid[j],means[j],flush=True)
        print('pilot',saved['net'][idx,0].mean())
    if '--save' in sys.argv:
        np.savez_compressed('net_calibration.npz',**saved)
        Path('net_policy.json').write_text(json.dumps(cfg,indent=2))
    else:
        ref=study.read('net_policy.json')
        for k,v in saved.items():
            np.testing.assert_allclose(v,np.load('net_calibration.npz')[k],atol=1e-9,rtol=0)
            for n in (0,*truth.SIZES):
                idx=[i for i,r in enumerate(dev) if n==0 or r['n']==n]
                means=v[idx].mean(0)
                assert abs(means[GRID[k].index(tuple(ref[str(n)][k]))]-means.min())<1e-12
if __name__=='__main__':main()
