"""Select H-minimizing settings on old observations, freeze before testing."""
import numpy as np,truth,study as sc,population as m,sys,json
from roots import Grid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
angles=[.15,.30,.45,.60,np.pi/4,1.,1.25,np.pi/2]
times=[0.,.06,.12,.18,.24,.30,.40,.55,.75]
angles+=list(np.pi-np.array(angles[:-1]))
times+=[.95,1.15,1.35,np.pi/2];times+=list(np.pi-np.array(times[1:-1]))
cs=[1.,.98,.95,.92,.90,.85,.80,.75,.7,.65,.60,.5,.4,.3,.2,.1,0.]
trial=[(k,a,t) for k in ('coherent','dephased') for a in angles for t in times]+[(k,c,0.) for k in ('independent','shared','shrink') for c in cs]
def evaluate(i):
    name,d,bits=truth.CASES[i];g=Grid(d,bits)
    W=truth.continuous_weights(name,g).mean(0)
    rows=[r for r in sc.read('development.json') if r['case']==name]
    out=[];start=perf_counter()
    kernels=[]
    for method,a,t in trial:
        if method=='shrink':kernels.append(None)
        elif method=='independent':kernels.append(m.independent(d,a))
        elif method=='shared':kernels.append(m.shared(d,a))
        else:kernels.append(m.gram(d,a,t,False,method=='dephased'))
    for r in rows[::4]:
        X=truth.data(name,g,r['n'],r['seed'])
        f=m.learn(X,bits,.1,.1);F=f.grouped()
        z=np.flatnonzero(np.sum(F*F,axis=1)>0.)
        scores=[]
        u=F[0];v=np.sqrt(f.p)-u;G=F[z]
        for K,(method,a,t) in zip(kernels,trial):
            if K is None:
                q=(u+a*v)**2;q/=q.sum()
            else:q=m.law(G,K[np.ix_(z,z)])
            scores.append(float(np.sqrt(max(0.,1.-W@np.sqrt(q)))))
        out.append(scores)
    print(name,len(out),perf_counter()-start,flush=True)
    return out
def report(y):
    av=np.mean(y,0)
    for method in ('coherent','dephased','independent','shared','shrink'):
        best=sorted((v,a,t) for v,(k,a,t) in zip(av,trial) if k==method)
        print(method,best[:6])
    print('unmodified',av[0])
if __name__=='__main__':
    if '--read' in sys.argv:report(np.load('dev.npy'));sys.exit()
    with ProcessPoolExecutor(max_workers=6) as pool:y=np.vstack(list(pool.map(evaluate,range(6))))
    report(y)
    if '--save' in sys.argv:np.save('dev.npy',y)
    else:np.testing.assert_allclose(y,np.load('dev.npy'),atol=1.e-10,rtol=0)
