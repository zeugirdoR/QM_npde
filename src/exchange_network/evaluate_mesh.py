"""Additional independent complete-graph study and certified simulation error."""
from concurrent.futures import ProcessPoolExecutor
import json,sys
from pathlib import Path
import numpy as np
import evaluate_net as ev,mesh,network as nw,study,trials,truth,overlap as o,turns
from experiment import comp,average,H
from collections import defaultdict
BASE=2926017269
def permutations(X,edges):
    amps={tuple(range(len(X))):1.}
    for i,j,a in edges:
        new=defaultdict(complex)
        for indices,c in amps.items():
            p=list(indices);p[i],p[j]=p[j],p[i]
            new[indices]+=np.cos(a)*c;new[tuple(p)]-=1j*np.sin(a)*c
        amps=new
    p=np.array(list(amps));v=np.array(list(amps.values()));G=X@X.T
    M=np.outer(v,v.conj()).real
    for i in range(1,len(X)):M*=G[p[:,i,None],p[None,:,i]]
    W=X[p[:,0]]
    return nw.law(np.einsum('ix,ix->x',W,M@W))
def job(args):
    i,n,j=args;name,d,b=trials.CASES[i];g=nw.Grid(d,b)
    seed=BASE+1000000*i+n+127*j;cfg=ev.policy()
    X,W=trials.sample(name,g,n,seed);w=W.mean(0)
    src=turns.source(g,X);N,P=nw.from_source(g,src)
    C=o.Cuts(src[2],o.split(d,b))
    edges=mesh.schedule(N.pulse(*cfg['net']));ed=mesh.schedule(N.pulse(*cfg['deph']))
    order=mesh.cutoff(N.X)
    y,bnd,tail=mesh.simulate(N.X,edges,order)
    q2,h2old,t2old=mesh.simulate(N.X,edges)
    first,h1,t1=mesh.simulate(N.X,edges,1)
    flip,h2,t2=mesh.simulate(N.X,mesh.schedule(N.pulse(*cfg['net']),-np.pi/2),order)
    q=dict(mesh=y,first=first,flip=flip,star=N.coherent(*cfg['net']),deph=mesh.dephased(N.X,ed),
           matched=mesh.dephased(N.X,edges),dual=P.shrink(*cfg['dual']),fair=N.dephased(*cfg['deph']),
           quad=o.positive(src[2]+.08**2*o.diag_phase2(C)),phase=N.phase(*cfg['phase']),pilot=src[2])
    info=dict(cut=order,second=h2old,second_delta=H(q2,y),bound=bnd,tail=tail,one_bound=h1,sign=H(y,flip),star=H(y,q['star']),first=H(y,first),flip_bound=h2)
    if d==2:
        exact=permutations(N.X,edges);info['actual']=H(exact,y);info['actual2']=H(exact,q2)
        assert info['actual']<bnd+1.e-12
        q['mesh']=exact;info['bound']=0.
    loss=lambda a:np.sqrt(np.maximum(0.,1.-np.sqrt(a)@w))
    return dict(n=n,case=name,seed=seed,res={k:float(loss(a)) for k,a in q.items()},info=info)
def report(rows):
    seeds={r['seed'] for r in rows}
    assert len(seeds)==len(rows)==384
    assert not seeds.intersection({r['seed'] for r in study.read('net_results.json')}|set(study.read('excluded.json')))
    for stress in (False,True):
        w=[r for r in rows if r['case'].startswith('sign')==stress]
        b=np.array([r['info']['bound'] for r in w])
        print('STRESS' if stress else 'ORDINARY',len(w),'mean bound',b.mean(),'max',b.max(),'mean tail',np.mean([r['info']['tail'] for r in w]))
        for key in ('sign','star','first','one_bound','second','second_delta'):
            print(key,'mean H',np.mean([r['info'][key] for r in w]))
        for key in w[0]['res']:
            print(key,'%.10f'%average(w,key),study.interval(w,'mesh',key))
        for name in sorted(set(r['case'] for r in w)):
            s=[r for r in w if r['case']==name]
            print(name,'mesh, bound, star, matched, deph, quad, dual',average(s,'mesh'),np.mean([r['info']['bound'] for r in s]),*[average(s,k) for k in ('star','matched','deph','quad','dual')])
    v=[r for r in rows if 'actual' in r['info']]
    print('Exact permutation tests',len(v),max(r['info']['actual'] for r in v),max(r['info']['actual2'] for r in v))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('mesh_results.json'));sys.exit()
    jobs=[(i,n,j) for i in range(9) for n in truth.SIZES for j in range(24 if i<6 else 16)]
    with ProcessPoolExecutor(7) as pool:rows=list(pool.map(job,jobs))
    report(rows)
    if '--save' in sys.argv:Path('mesh_results.json').write_text(json.dumps(rows,separators=(',',':')))
    else:
        for r,s in zip(rows,study.read('mesh_results.json'),strict=True):
            assert r['seed']==s['seed'] and max(abs(v-s['res'][k]) for k,v in r['res'].items())<1.e-8
            assert abs(r['info']['bound']-s['info']['bound'])<1.e-10
