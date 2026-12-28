"""Paired end-to-end statistical comparisons. All training data are ordinary rows."""
import numpy as np,json,math,sys
from pathlib import Path
import overlap as o,study,bench,adaptive as a,general,truth,dynamics as dy,fast_control
from roots import Grid
MAIN=('base','A','AB','BA','weak','repeat')
WIDE=('wide','wide_rev','wide_weak')
def scores(z,S,n,tau,score,stream,valid=None,reps=6,methods=MAIN,signed=False):
    D=len(z);v=z/np.sqrt(S);out={}
    T,c,R=a.budget(S,tau,D,n)
    for name in methods:
        rng=np.random.default_rng(stream)
        q,g=o.run(v,name);y=g*np.sqrt(S)
        h0=score(*a.direct(y,tau,valid))
        vals=[]
        for j in range(reps):
            ct=rng.multinomial(T,q/q.sum());idx=a.screen(ct,c,valid)
            run=[]
            for r in (R,8*R):
                w=dy.shot(q,y,S,idx,r,rng);k=abs(w)>=tau
                run.append(score(idx[k],w[k]))
            vals.append(run)
        out[name]=[h0,*np.mean(vals,axis=0).tolist(),float(np.vdot(g,g).real),float(.5*abs(q-abs(v)**2).sum())]
    return out
def signed(case,seed,methods=MAIN+WIDE):
    X,P,_=study.data(case,seed)
    A,z,S=bench.prep(X);tau=math.sqrt(2*np.log(study.D)/study.n)
    def sc(i,x):return study.evaluate(P,(i,x))
    return dict(seed=seed,case=case,res=scores(z,S,study.n,tau,sc,seed+420105,methods=methods,signed=True))
def grid(g,W,law,n,seed,methods=MAIN):
    X=truth.data(law,g,n,seed)
    z=general.spectrum(g,g.counts(X)/n);z[0]=0;S=np.vdot(z,z).real
    valid=general.conjugates(g)[1];tau=np.sqrt(np.log(g.M)/n)
    def sc(i,x):return truth.assess(general.full(g,i,x),W)['H']
    res=scores(z,S,n,tau,sc,seed+751873,valid,methods=methods)
    return dict(seed=seed,case=law,n=n,res=res,grid=truth.assess(fast_control.fit(g,X),W)['H'])
def summary(rows):
    names=list(rows[0]['res'])
    print('methods',*names)
    for name in list(dict.fromkeys(x['case'] for x in rows))+['ALL']:
        z=[u for u in rows if u['case']==name or name=='ALL']
        b=np.array([[r['res'][k] for k in names] for r in z])
        print(name,len(z),'classical grid' if 'grid' in z[0] else '',np.mean([x['grid'] for x in z]) if 'grid' in z[0] else '')
        for j,label in enumerate(['exact','standard','8x','retained signal','TV']):
            print(label,*['%.6f'%x for x in b.mean(0)[:,j]])
        if name=='ALL':
            for j,k in enumerate(names[1:],1):
                print(k,'paired H delta vs base',bench.interval(b[:,j,1]-b[:,0,1]))
def build(root):
    rows=[]
    if root=='signed':
        for k,case in enumerate(study.CASES):
            rows.extend(signed(case,1046853110+1000*k+j) for j in range(24))
    else:
        for l,(law,d,b) in enumerate(truth.CASES):
            g=Grid(d,b);W=truth.continuous_weights(law,g)
            for n in truth.SIZES:
                for j in range(20):
                    rows.append(grid(g,W,law,n,1732350103+100000*l+n+j*31,MAIN))
    return rows
if __name__=='__main__':
    root=sys.argv[1];file=Path(root+'.json')
    if '--read' in sys.argv:rows=json.loads(file.read_text())
    else:
        rows=build(root)
        if '--check' in sys.argv:
            old=json.loads(file.read_text());assert len(rows)==len(old)
            for x,y in zip(rows,old):
                assert x['seed']==y['seed']
                for k,v in x['res'].items():assert np.allclose(v,y['res'][k],atol=1.e-10,rtol=0)
        else:file.write_text(json.dumps(rows,separators=(',',':')))
    summary(rows)
