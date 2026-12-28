"""Compile an actual two-fold 3D fit. Replay every program independently."""
import numpy as np,sys,json
from pathlib import Path
from itertools import product
import signed as s,twopop as tp,study,tp_gates as gt
from roots import Grid
def run(save):
    rng=np.random.default_rng(5911)
    X=rng.random((384,3));X[:,1]=(X[:,0]+.23*rng.normal(size=len(X)))%1.
    g=Grid(3,1);folds=s.split(g,X);P=study.read('tp_policy.json')['0']
    out={}
    for j,v in enumerate(folds):
        for k in ('net','pair','deph'):
            p=P[k];r,b,edges=tp.program(v,p);a=tp.axis(v,p[0]);marg=[]
            for sign in (1,-1):
                name='tp_fit_'+str(j)+'_'+k+('_pos' if sign==1 else '_neg')+'.qasm'
                code=gt.compile_qasm(r,b,[(u,sign*t,sign*f) for u,t,f in edges])
                path=Path(name)
                if save:path.write_text(code)
                h=gt.replay(path.read_text());marg.append(h)
                ref=tp.run(a,b,[p[2],sign*p[3],p[4],p[5]])[0][0]
                np.testing.assert_allclose(h,ref,rtol=0.,atol=2e-11)
                out[name]=dict(gates=gt.inventory(code),edges=len(edges),mass=h.tolist(),err=float(max(abs(h-ref))))
                print(name,gt.inventory(code),len(edges),'pulses; max error %.3g'%max(abs(h-ref)))
            np.testing.assert_allclose(np.mean(marg,0),tp.predict(v,p,'deph'),atol=2e-11,rtol=0.)
            if k=='net':
                # Deliberately exhaustive, verifying the additional per-pulse control.
                law=np.zeros_like(r)
                for signs in product((-1.,1.),repeat=len(edges)):
                    y=b.copy();z=np.zeros_like(y)
                    for sign,(u,t,_) in zip(signs,edges):
                        h0,h1=y@u,z@u
                        y+=u*((np.cos(t)-1.)*h0-sign*np.sin(t)*h1)
                        z+=u*((np.cos(t)-1.)*h1+sign*np.sin(t)*h0)
                    law+=((y@y)*r*r+z*z+2*(b@r)*r*z)/2**len(edges)
                np.testing.assert_allclose(law,tp.step_pinching(a,b,p[2],p[3],p[5]),atol=2e-11,rtol=0.)
    if save:Path('tp_fit.json').write_text(json.dumps(out,indent=2))
    ref=study.read('tp_fit.json')
    for k,x in out.items():
        assert ref[k]['gates']==x['gates']
        np.testing.assert_allclose(ref[k]['mass'],x['mass'],rtol=0,atol=2.e-11)
    print('Largest marginal deviation',max(x['err'] for x in out.values()))
if __name__=='__main__':run('--save' in sys.argv)
