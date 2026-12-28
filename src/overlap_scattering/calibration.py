"""Fresh tests. Compensate for the complex direct path with a deterministic coefficient scaling."""
import json,sys,math,numpy as np
from pathlib import Path
import general,truth,fast_control,adaptive as a,dynamics as dy,overlap as o,bench
from roots import Grid
def direct(name,D):
    seq=o.sequence(name,D.bit_length()-1)
    return np.prod([o.ab(t)[0] for j,t in seq])
def trial(g,W,law,n,seed):
    X=truth.data(law,g,n,seed);z=general.spectrum(g,g.counts(X)/n);z[0]=0.
    S=float(np.vdot(z,z).real);valid=general.conjugates(g)[1];tau=np.sqrt(np.log(g.M)/n)
    def score(i,w):return truth.assess(general.full(g,i,w),W)['H']
    out={}
    for tag,mode in [('base','base'),('matched_budget','base'),('raw','AB'),('phase','AB'),('calibrated','AB'),('small','weak')]:
        q,u=o.run(z/np.sqrt(S),mode);y=u*np.sqrt(S)
        r=direct(mode,g.M)
        scale=r if tag in ('calibrated','small') else (r/abs(r) if tag=='phase' else 1.)
        effort=abs(direct('AB',g.M)) if tag=='matched_budget' else abs(scale)
        T,c,R=a.budget(S/effort**2,tau,g.M,n)
        if tag=="matched_budget":c=math.ceil(T*tau**2/(2*S))
        baseline=score(*a.direct(y/scale,tau,valid))
        rng=np.random.default_rng(seed+430179);hs=[]
        for _ in range(6):
            ct=rng.multinomial(T,q);ids=a.screen(ct,c,valid)
            w=dy.shot(q,y,S,ids,R,rng)/scale;keep=abs(w)>=tau
            hs.append(score(ids[keep],w[keep]))
        out[tag]=[baseline,float(np.mean(hs)),T,R]
    return dict(seed=seed,n=n,case=law,res=out,grid=truth.assess(fast_control.fit(g,X),W)['H'])
def summary(rows):
    for law in [x[0] for x in truth.CASES]+['ALL']:
        r=[x for x in rows if law=='ALL' or x['case']==law]
        print(law,len(r),'grid',np.mean([x['grid'] for x in r]))
        for k in r[0]['res']:
            z=np.array([x['res'][k] for x in r])
            print(k,*np.round(z.mean(0)[:2],7),'median T,R',np.median(z[:,2:],0))
            if law=='ALL':print('paired H difference from base',bench.interval(z[:,1]-[x['res']['base'][1] for x in r]))
if __name__=='__main__':
    file=Path('calibration.json')
    if '--read' in sys.argv:r=json.loads(file.read_text())
    else:
        r=[]
        for l,(law,d,b) in enumerate(truth.CASES):
            g=Grid(d,b);W=truth.continuous_weights(law,g)
            for n in truth.SIZES:
                r.extend(trial(g,W,law,n,860433710+l*100000+n+13*j) for j in range(12))
        if '--check' in sys.argv:
            for x,y in zip(r,json.loads(file.read_text())):
                assert x['seed']==y['seed']
                for k in x['res']:assert np.allclose(x['res'][k],y['res'][k],rtol=0,atol=1e-10)
        else:file.write_text(json.dumps(r,separators=(',',':')))
    summary(r)
