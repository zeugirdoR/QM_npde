"""Policy selection using 96 historical draws. No test observations enter the search."""
import numpy as np,sys,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import overlap as o,truth,study
A=[0.,.0025,.005,.0075,.01,.0125,.015,.0175,.02,.0225,.025,.0275,.03,.0325,.035,.0375,.04,.0425,.045,.0475,.05,.055,.06,.065,.07,.075,.08,.09,.10,.12,.15,.2,.275,.35,.45,.6,.8,1.,1.25,np.pi/2]
B=[float(j*np.pi/16) for j in range(-7,9)]
PAIRS=[(a,b) for a in A for b in B if a or b==0]
T=A+[.11,.125,.14,.16,.18,.225,.25,.3,.4,.5,.7,.9,1.1,1.4,1.8,2.,2.5,3.,4.,6.]
GRID=dict(walk=PAIRS,returned=A,mix=PAIRS,small=PAIRS,phase=T,phase_noise=T,noise2=T,phase2=T)
def weights(x,n):
    # Exact real Fourier interpolation for a polynomial of degree n in exp(2it).
    base=np.arange(2*n+1)*np.pi/(2*n+1)
    return (1+2*np.cos(2*(np.asarray(x)[:,None,None]-base[None,:,None])*np.arange(1,n+1)).sum(2))/(2*n+1)
aa,bb=np.array(PAIRS).T
interp=(weights(aa,3)[:,:,None]*weights(bb,2)[:,None,:]).reshape(-1,35)
ret=weights(A,3)
Wmix=np.stack([o.mixweights(*z) for z in PAIRS])
W2=np.stack([o.w2weights(*z) for z in PAIRS])
def walk_grid(C):
    base=np.stack([C.walk(i*np.pi/7,j*np.pi/5) for i in range(7) for j in range(5)])
    q=o.clean(interp@base)
    for h in (23,177,399):assert np.max(abs(C.walk(*PAIRS[h])-q[h]))<1.e-11
    return q
def scores(r):
    name=r['case'];_,d,b=next(v for v in truth.CASES if v[0]==name)
    g=o.many.Grid(d,b)
    C=o.fit(truth.data(name,g,r['n'],r['seed']),b).cuts
    w=np.load('weights_'+name+'.npy').mean(0)
    H=lambda q:np.sqrt(np.maximum(0.,1.-np.sqrt(np.maximum(0.,q))@w))
    phase=np.stack([C.phase(t) for t in T])
    noise=np.stack([C.phase_noise(t) for t in T])
    rbase=np.stack([C.recorded(j*np.pi/7) for j in range(7)])
    rgrid=o.clean(ret@rbase)
    assert np.max(abs(C.recorded(.03)-rgrid[A.index(.03)]))<1e-11
    return dict(phase=H(phase),phase_noise=H(noise),
                noise2=H(o.positive(C.p+np.outer(np.array(T)**2,o.diag_phase2(C)))),
                phase2=H(o.positive(C.p+np.outer(np.array(T)**2,C.phase2()))),
                walk=H(walk_grid(C)),returned=H(rgrid),
                mix=H(Wmix@C.word_table().reshape(12,-1)),
                small=H(o.positive(C.p+W2@C.walk2())))
def main():
    if '--read' in sys.argv:saved=np.load('calibration.npz')
    else:
        with ProcessPoolExecutor(max_workers=7) as pool:out=list(pool.map(scores,study.read('development.json')[::6]))
        saved={k:np.stack([r[k] for r in out]) for k in GRID}
    cfg={}
    for k,grid in GRID.items():
        means=saved[k].mean(0);j=np.argmin(means);cfg[k]=grid[j]
        print(k,cfg[k],means[j],flush=True)
    print('pilot',saved['phase'][:,0].mean())
    if '--save' in sys.argv:
        np.savez_compressed('calibration.npz',**saved)
        Path('policy.json').write_text(json.dumps(cfg,indent=2))
    else:
        ref=study.read('policy.json')
        for k,v in saved.items():
            np.testing.assert_allclose(v,np.load('calibration.npz')[k],atol=1e-9,rtol=0)
            assert abs(v[:,GRID[k].index(tuple(ref[k]) if isinstance(ref[k],list) else ref[k])].mean()-v.mean(0).min())<1e-12
if __name__=='__main__':main()
