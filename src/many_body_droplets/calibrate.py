"""Fixed policy grids. No test draw is used to choose a setting."""
from pathlib import Path
import json,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import study,truth,many
# Both signs. 0 and 1/3 included. Dephasing independently covers the same mixture weights.
U=sorted(set([0.,.0005,.001,.002,.004,.006,.008,.01,.012,.015,.018,1/3]+[i/100 for i in range(2,101)]))
PAIRS=[(x,s) for x in U for s in ([1,-1] if x!=0 else [1])]
MIX=sorted(set([x**4 for x in U]+[(x-.5*x*x)**2 for x in U]+[x/10000 for x in range(1,51)]))
ETA=sorted(set([0.]+[s*x for s in (-1,1) for x in [.0001,.00025,.0005,.001,.002,.003,.004,.005,.0075,.01,.015,.02,.025,.03,.04,.05,.06,.08,.1,.125,.15,.175,.2,.25,.3,.4,.5,.65,.8,1.,1.5,2.]]))
def train(r):
    name=r['case'];_,d,b=next(x for x in truth.CASES if x[0]==name)
    X=truth.data(name,many.Grid(d,b),r['n'],r['seed'])
    f=many.fit(X,b);p=f.p;D,F,T,mu=many.components(p,f.k)
    w=np.load('weights_'+name+'.npy').mean(0)
    def H(q):return np.sqrt(max(0.,1-np.sqrt(np.maximum(q,0.))@w))
    def root(e):
        a=np.sqrt(p)+e*T
        return H(a*a/(a@a))
    return [[H(p+a*D+c*F) for a,c in [many.coeff(*z) for z in PAIRS]],
            [H(p+x*D) for x in MIX],[root(e) for e in ETA]]
def develop():return study.read('development.json')[::6]
def main():
    choices={}
    if '--read' in sys.argv:out=np.load('calibration.npz')
    else:
        with ProcessPoolExecutor(max_workers=8) as pool:values=list(pool.map(train,develop()))
        out={k:np.array(v) for k,v in zip(('coherent','dephased','tangent'),zip(*values))}
    for name,grid in [('coherent',PAIRS),('dephased',MIX),('tangent',ETA)]:
        loss=out[name].mean(0);i=np.argmin(loss)
        choices[name]=grid[i]
        print(name,[(grid[j],round(loss[j],10)) for j in np.argsort(loss)[:4]])
    print('pilot',out['coherent'][:,0].mean(),len(develop()))
    if '--save' in sys.argv:
        Path('frozen.json').write_text(json.dumps(choices,indent=2));np.savez('calibration.npz',**out)
    else:
        assert json.loads(json.dumps(choices))==study.read('frozen.json')
        for key in out:np.testing.assert_allclose(out[key],np.load('calibration.npz')[key],atol=1e-10,rtol=0)
if __name__=='__main__':main()
