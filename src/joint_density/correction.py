"""Check the first-order correction on fresh rows against a matched classical control."""
import sys,json
from pathlib import Path
import numpy as np
from roots import Grid
import truth,fast_control,fast_ab,overlap
from routed import pilot
from compare import interval

def correction(g):
    c=np.prod([overlap.ab(t)[0] for _,t in overlap.sequence('AB',g.m)])
    return float(1/(2-c.real))
def trial(g,W,law,N,seed):
    X=truth.data(law,g,N,seed)
    r=correction(g);D=g.M
    def smooth(x):return r*x+(1.-r)/D
    def H(q):return truth.assess(q,W)['H']
    res={}
    for tag,p in [('root',pilot(g.counts(X))),('sel',fast_control.fit(g,X))]:
        q=fast_ab.law(g,np.sqrt(p))
        rng=np.random.default_rng(seed+41779);T=16*D
        y=[rng.multinomial(T,q)/T for _ in range(6)]
        res[tag]=[H(p),H(smooth(p)),H(q),H(smooth(q)),np.mean([H(u) for u in y]),np.mean([H(smooth(u)) for u in y])]
    return dict(seed=seed,case=law,n=N,res=res)
def summary(rows):
    print('rho',correction(Grid(2,2)))
    print('columns: pilot, shrunk pilot, AB, calibrated AB, finite AB, calibrated finite AB')
    for tag in ['root','sel']:
        v=np.array([r['res'][tag] for r in rows]);print(tag,len(rows),v.mean(0).round(7))
        print('calibrated AB minus pilot exact, finite',interval(v[:,3]-v[:,0]),interval(v[:,5]-v[:,0]))
        print('finite calibrated AB minus selector',interval(v[:,5]-[r['res']['sel'][0] for r in rows]))
if __name__=='__main__':
    file=Path('correction.json')
    if '--read' in sys.argv:r=json.loads(file.read_text())
    else:
        r=[]
        for l,(law,d,b) in enumerate(truth.CASES):
            g=Grid(d,b);W=truth.continuous_weights(law,g)
            for N in truth.SIZES:
                r.extend(trial(g,W,law,N,80702513+100000*l+N+17*j) for j in range(6))
        if '--save' in sys.argv:file.write_text(json.dumps(r,separators=(',',':')))
        else:
            q=json.loads(file.read_text());assert len(q)==len(r)
            for x,y in zip(r,q):
                assert x['seed']==y['seed']
                for k in x['res']:assert np.allclose(x['res'][k],y['res'][k],rtol=0,atol=1.e-10)
    summary(r)
