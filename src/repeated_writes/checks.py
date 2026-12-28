"""Independent gate execution, reflection channels, path collisions and perturbation checks."""
import numpy as np,sys,json
from pathlib import Path
from collections import Counter
import rewrite as r, rewrite_gate as gate,truth,study as sc,device,algebra,cubic,depth,timing
from experiment import angles
def enumerate_paths(f,specs):
    # Independent implementation of input -> Pauli histories. Use a complex FFT and scalar signs.
    paths=[(0,f.s)]
    for name,mask,i,axis,a in specs:
        out=[];g=f.g;j=(i+1)%g.d
        for index,z in paths:
            if name=='W':v=r.tr.walsh(mask*r.tr.walsh(z))
            else:
                perm=r.shear(g,i) if name=='S' else np.arange(g.M)
                v=r.tr.fourier(g,mask*r.tr.fourier(g,z[perm]),True).real[perm]
            sign=(-1)**((index>>i)&1)
            if axis=='Z':sign*=(-1)**((index>>j)&1)
            destination=index^(1<<i)
            if axis=='X':destination^=1<<j
            out += [(index,z+(np.cos(a)-1.)*v),(destination,sign*np.sin(a)*v)]
        paths=out
    psi=np.zeros((1<<g.d,g.M));p=np.zeros(g.M)
    for y,v in paths:psi[y]+=v;p+=v**2
    return np.sum(psi**2,axis=0),p
def gates(save):
    choice=sc.read('choice.json');meta={}
    for tag,law,d,bits,seed in [('small','curve',2,2,841308),('three','mixture',3,2,841327)]:
        g=r.Grid(d,bits);X=truth.data(law,g,128,seed);fit=r.learn(X,bits)
        a,b=angles('coherent',d,choice);a0,b0=angles('dephased',d,choice)
        settings=[('learned',a,b,False,False),('matched',a,b,True,False),
                  ('retuned',a0,b0,True,False),('reverse',a,b,False,True)]
        if d==2:
            settings+=[('minus',-2.4,1.6,False,False),('plus',2.4,1.6,False,False),
                       ('minus_record',-2.4,1.6,True,False),('plus_record',2.4,1.6,True,False)]
        rec=dict(seed=seed,law=law,n=128,d=d,bits=bits,p=(fit.s**2).tolist(),wm=[np.flatnonzero(v).tolist() for v in fit.wm],
                 fm=[np.flatnonzero(v).tolist() for v in fit.fm],algebra=algebra.witness(fit),programs={})
        for name,alpha,beta,dep,rev in settings:
            spec=fit.specs(alpha,beta,reverse=rev)
            prog,ops=gate.compile_circuit(g,fit.s**2,spec,dep);path=Path(tag+'_'+name+'.qasm')
            if save:path.write_text(prog)
            assert path.read_text()==prog
            p,_=device.simulate(prog)
            q=fit.dephased(alpha,beta,reverse=rev) if dep else fit.exact(alpha,beta,reverse=rev)
            qhist=enumerate_paths(fit,spec)[int(dep)]
            err=float(max(max(abs(qhist-q)),max(abs(p-q))))
            assert err<1.e-11
            inv=dict(Counter(o[0] for o in ops))
            rec['programs'][name]=dict(a=alpha,b=beta,record=dep,reverse=rev,qubits=g.m+d+dep*(len(spec)-1),
                                       gates=inv,depth=timing.wiredepth(ops),expected=q.tolist(),maxerr=err)
            print(tag,name,inv,timing.wiredepth(ops),err,flush=True)
        if d==2:
            q=lambda name:np.array(rec['programs'][name]['expected'])
            edges=np.flatnonzero(q('minus')>q('plus')+1e-13)
            vals={k:float(sum(q(k)[edges])) for k in ('minus','plus','minus_record','plus_record')}
            assert max(abs(q('minus_record')-q('plus_record')))<1e-12
            print('sign witness',edges,vals)
            rec['event']=edges.tolist();rec['expected_event']=vals
        meta[tag]=rec
    if save:Path('examples.json').write_text(json.dumps(meta,indent=2))
def identities():
    choice=sc.read('choice.json')
    for d in range(2,7):
        g=r.Grid(d,2 if d<5 else 1);rng=np.random.default_rng(153016+d)
        s=rng.normal(size=g.M);s=abs(s)/np.linalg.norm(s);ix=r.partners(g)
        def mask():
            y=rng.random(g.M)<.6
            return y&y[ix]
        fit=r.Fitted(g,s,[rng.random(g.M)<.5 for i in range(d)],[mask() for i in range(d)])
        a,b=angles('coherent',d,choice)
        assert np.max(abs(fit.exact(a,b)-fit.exact(a,-b)))<1e-12
        assert np.max(abs(fit.exact(a,b,rounds=1)-fit.dephased(a,b,rounds=1)))<1e-12
        assert np.max(abs(fit.dephased(a,b)-depth.exact_deph(fit,fit.specs(a,b))))<1e-11
        if d<=4:
            for rr in [False,True]:
                q,dp=enumerate_paths(fit,fit.specs(a,b,reverse=rr))
                assert max(abs(q-fit.exact(a,b,reverse=rr)))<1e-12
                assert max(abs(dp-fit.dephased(a,b,reverse=rr)))<1e-12
        errors=[]
        for t in (.15,.075,.0375):
            q2,z=cubic.series(fit,a*t,b*t)
            errors.append(float(np.linalg.norm(fit.exact(a*t,b*t)-q2-z)))
        ratios=np.array(errors[:-1])/errors[1:]
        print('d',d,'errors',errors,'ratios',ratios)
        assert np.all((ratios>13)&(ratios<19))
    print('path, echo, sign and fourth-order remainder tests passed')
if __name__=='__main__':identities();gates('--save' in sys.argv)
