"""Fresh fixed design test for the two entangling pulses, with an 8x phase readout control."""
import numpy as np,json
from pathlib import Path
from roots import Grid
import general,truth,fast_control,adaptive as a,twobody,dynamics as dy,bench

def trial(law,g,W,n,seed):
    x=truth.data(law,g,n,seed);p=g.counts(x)/n
    z=general.spectrum(g,p);z[0]=0;S=float(np.vdot(z,z).real)
    valid=general.conjugates(g)[1];tau=np.sqrt(np.log(g.M)/n)
    T,c,R=a.budget(S,tau,g.M,n)
    def score(ids,y):return truth.assess(general.full(g,ids,y),W)['H']
    out={}
    for method in ('base','detune_turn','turn_detune'):
        v=z/np.sqrt(S)
        if method=='base':q,b=abs(v)**2,v
        else:q,b=twobody.evolve(v,method)
        y=b*np.sqrt(S)
        ideal=score(*a.direct(y,tau,valid))
        rng=np.random.default_rng(seed+124783);H=[]
        for j in range(6):
            ct=rng.multinomial(T,q/q.sum());ids=a.screen(ct,c,valid)
            h=[]
            for r in (R,8*R):
                w=dy.shot(q,y,S,ids,r,rng);k=abs(w)>=tau
                h.append(score(ids[k],w[k]))
            H.append(h)
        out[method]=[ideal,*np.mean(H,0).tolist()]
    return dict(seed=seed,law=law,N=n,grid=truth.assess(fast_control.fit(g,x),W)['H'],**out)

def summary(z):
    for k in [l[0] for l in truth.CASES]+['ALL']:
        u=[x for x in z if k=='ALL' or x['law']==k]
        v=np.array([[x[t] for t in ('base','detune_turn','turn_detune')] for x in u])
        print(k,len(u),'ideal, standard, 8x by row (uncoupled / detuning first / transfer first), grid',np.mean([x['grid'] for x in u]))
        print(v.mean(0))
        if k=='ALL':
            for i in range(3):
                print('paired vs uncoupled',i,bench.interval(v[:,1,i]-v[:,0,i]))
            print('order effect H',bench.interval(v[:,1,1]-v[:,2,1]))
if __name__=='__main__':
    import sys
    if '--read' in sys.argv:z=json.loads(Path('confirm.json').read_text())
    else:
        z=[]
        for j,(law,d,b) in enumerate(truth.CASES):
            g=Grid(d,b);W=truth.continuous_weights(law,g)
            for n in truth.SIZES:
                z.extend(trial(law,g,W,n,833410102+j*100000+n+43*i) for i in range(20))
        if '--check' in sys.argv:
            old=json.loads(Path('confirm.json').read_text())
            for u,w in zip(z,old):
                assert u['seed']==w['seed'] and all(np.allclose(u[t],w[t],atol=1e-11,rtol=0) for t in ('base','detune_turn','turn_detune','grid'))
        else:Path('confirm.json').write_text(json.dumps(z,indent=1))
    summary(z)
