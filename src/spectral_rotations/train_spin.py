"""Fixed calibration grids on 96 historical draws. No access to evaluation samples."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np,sys,json
from pathlib import Path
import study,truth,rotations as rot
from functools import lru_cache
T=[0.,.01,.02,.03,.04,.05,.06,.07,.08,.09,.1,.12,.14,.16,.18,.2,.225,.25,.275,.3,.325,.35,.4,.45,.5,.6,.7,.8,.9,1.,1.25,1.5,2.,2.5,3.,3.5,4.,5.,6.,8.,10.,12.]
A=[0.,.01,.015,.02,.025,.03,.035,.04,.045,.05,.055,.06,.065,.07,.075,.08,.09,.10,.12,.14,.16,.18,.2,.25,.3,.35,.4,.5,.6,.7,.85,1.,1.25,1.5]
B=[i*np.pi/16 for i in range(-7,9)]
PAIRS=[(a,float(b)) for a in A for b in B if a or b==0.]
MIX=[0.,.0001,.00025,.0005,.00075,.001,.00125,.0015,.00175,.002,.00225,.0025,.00275,.003,.00325,.0035,.00375,.004,.0045,.005,.006,.008,.01,.015,.02,.03,.05,.08,.1,.15,.25,.5,.75,1.]
W=sorted(set([v/2 for v in MIX]+[1-v/2 for v in MIX]))
def sequence(d,params,n=None):
    if n is None:n=rot.length(d)
    return rot.schedule(n,params[0]/np.sqrt(n),params[1])
@lru_cache(None)
def branch_probs(d):
    return np.stack([rot.words(sequence(d,params),'mix') for params in PAIRS])
def subset():return study.read('development.json')[::6]
def scores(r):
    name=r['case'];_,d,b=next(v for v in truth.CASES if v[0]==name)
    f=rot.fit(truth.data(name,rot.many.Grid(d,b),r['n'],r['seed']),b)
    w=np.load('weights_'+name+'.npy').mean(0)
    R=f.spectrum();n=rot.length(d);p=R.p;M=R.M
    loss=lambda q:np.sqrt(np.maximum(0.,1-np.sqrt(np.maximum(0.,q))@w))
    ang=R.phase(np.array(T))
    x=np.ones((len(PAIRS),len(R.lam)),complex);h=np.zeros_like(x)
    a,b=np.array(PAIRS).T;a=a[:,None]/np.sqrt(n);b=b[:,None]
    c,s=np.cos(a),-1j*np.sin(a);l=R.lam
    for j in range(n):
        x,h=(c+s*l)*x+s*(1-l*l)*h,s*x+(c-s*l)*h
        if j<n-1:x*=np.exp(-1j*b);h*=np.exp(1j*b)
    walk=np.concatenate([loss(R.read(x[i:i+32],h[i:i+32])) for i in range(0,len(x),32)])
    dp=branch_probs(d)@R.table(n)
    return dict(walk=walk,mix=loss(dp),phase=loss(ang),pinch=loss(.25*(p+ang)+.5*M),
        relaxed=np.array([loss((1-v)**2*p+2*v*(1-v)*M+v*v*ang) for v in W]),
        product=loss(np.stack([(1-v)*p+v*M for v in MIX])),
        phase2=loss(np.stack([R.phase2(t*t) for t in T])),
        hybrid=np.array([loss((1-v)*ang+v*M) for v in MIX]))
def run():
    if '--read' in sys.argv:results=np.load('spin_calibration.npz')
    else:
        with ProcessPoolExecutor(max_workers=6) as pool:rows=list(pool.map(scores,subset()))
        results={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    cfg={}
    for k,M in results.items():
        s=M.mean(0);i=np.unravel_index(s.argmin(),s.shape)
        if k in ('walk','mix'):cfg[k]=PAIRS[i[0]]
        elif k in ('relaxed','hybrid'):cfg[k]=[(W if k=='relaxed' else MIX)[i[0]],T[i[1]]]
        else:cfg[k]=(MIX if k=='product' else T)[i[0]]
        print(k,cfg[k],s[i])
    print('initial',results['phase'][:,0].mean())
    if '--save' in sys.argv:
        np.savez_compressed('spin_calibration.npz',**results)
        Path('spin_config.json').write_text(json.dumps(cfg,indent=2))
    else:
        assert json.loads(json.dumps(cfg))==study.read('spin_config.json')
        for k,v in results.items():np.testing.assert_allclose(v,np.load('spin_calibration.npz')[k],atol=2.e-9,rtol=0)
if __name__=='__main__':run()
