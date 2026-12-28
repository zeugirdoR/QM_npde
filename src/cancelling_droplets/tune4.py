"""Freeze settings from historical draws. Primary score is ordinary continuous H."""
from pathlib import Path
import sys,json
import fourth as m, numpy as np, truth,study as sc
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
T=[0.,.10,.175,.225,.275,.325,.375,.425,.475,.525,.575,.625,.675,.725,.775,.85,.95,1.05,1.2,1.4,np.pi/2]
S=[0.,.10,.2,.3,.4,.5,.6,.7,.8,.9,1.,1.15,1.3,1.45,1.6,1.8,2.,2.2,2.4,2.65,2.9,np.pi]
ETA=[0.,.0025,.005,.01,.015,.02,.03,.04,.06,.08,.1,.125,.15,.2,.25,.3,.375,.45,.55,.7,.85,1.,1.25,1.5,2.]
PROBS=sorted(set([0.,.0005,.001,.002,.004,.008,.012,.016,.02,.025,.03,.04,.05,.06,.075,.10,.125,.15,.20,.25,.3,.4,.5]+[float(m.phi(k)) for k in T]))
GRID=dict(strict=T,short=S,proxy=ETA,shortproxy=ETA,dephased=PROBS)
def run(task):
    idx,h=task;name,d,b=truth.CASES[idx];g=m.Grid(d,b)
    W=np.load('weights_'+name+'.npy').mean(0)
    rows=[r for r in sc.read('development.json') if r['case']==name][::6][h::2]
    out={k:[] for k in GRID}
    for z in rows:
        f=m.learn(truth.data(name,g,z['n'],z['seed']),b);p=f.s**2
        Y=m.reflection_table(f);short=m.short4(f)
        H=lambda q:float(np.sqrt(max(0.,1.-np.sqrt(q)@W)))
        out['strict'].append([H(f.law(a)) for a in T])
        out['short'].append([H(f.law(a,'short')) for a in S])
        out['proxy'].append([H(f.proxy(e)) for e in ETA])
        out['shortproxy'].append([H(m.normalize_positive(p+e*short)) for e in ETA])
        out['dephased'].append([H(m.deph_law(Y,u)) for u in PROBS])
    return out
def report(y):
    config={}
    for k,vals in GRID.items():
        z=sorted(zip(y[k].mean(0),vals))
        print(k,z[:5],'init',y[k][:,0].mean());config[k]=float(z[0][1])
    return config
if __name__=='__main__':
    if '--read' in sys.argv:report(np.load('dev4.npz'));sys.exit()
    t=perf_counter()
    with ProcessPoolExecutor(max_workers=10) as pool:
        z=list(pool.map(run,[(i,h) for i in range(6) for h in (0,1)]))
    y={k:np.vstack([row[k] for row in z]) for k in GRID}
    config=report(y);print('elapsed',perf_counter()-t)
    if '--save' in sys.argv:
        Path('choice4.json').write_text(json.dumps(config,indent=2));np.savez('dev4.npz',**y)
    else:
        assert config==sc.read('choice4.json')
        for k in GRID:np.testing.assert_allclose(y[k],np.load('dev4.npz')[k],atol=1.e-9,rtol=0)
