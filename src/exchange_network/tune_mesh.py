"""Check independent tuning on the complete graph. Development data only."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np,sys,json
import network as nw,mesh,study,calibrate,dephase_check as dc
from experiment import comp,average
def sweep1(X,d,grid):
    V,alpha,z,p=mesh.split(X);a0=np.prod(alpha)
    t=np.array(grid)/d
    n=len(t);r=len(z[0])
    Y=np.broadcast_to(a0*z,(n,*z.shape)).astype(complex)
    for i,j,a in mesh.schedule(np.zeros(2*d)):
        if i==0:a=t[:,(j-1)%2,None]
        b=-1j*np.sin(a)*np.exp(1j*a)
        delta=b*(Y[:,j]-Y[:,i]);Y[:,i]+=delta;Y[:,j]-=delta
    hub=a0*V[0]+Y[:,0]@V[1:]
    return nw.law(abs(hub)**2+(1-a0*a0-(abs(Y[:,0])**2).sum(1))[:,None]*V[0]**2)
def first_stage(row):
    X,d,w=dc.data(row);q=sweep1(X,d,calibrate.ROT)
    spec=calibrate.ROT[151]
    assert max(abs(q[151]-mesh.simulate(X,mesh.schedule(nw.angles(d,*spec)),1)[0]))<1e-12
    return np.sqrt(np.maximum(0.,1.-np.sqrt(q)@w))
def shortlist(job):
    row,grid=job
    X,d,w=dc.data(row)
    out=[]
    for a,b in grid:
        q,h,t=mesh.simulate(X,mesh.schedule(nw.angles(d,a,b)),2)
        out.append([np.sqrt(max(0.,1.-np.sqrt(q)@w)),h])
    return np.array(out)
def test(job):
    row,pol=job
    from evaluate_mesh import permutations
    X,d,w=dc.data(row)
    edges=mesh.schedule(nw.angles(d,*pol))
    if d==2:q,h=permutations(X,edges),0.
    else:q,h,_=mesh.simulate(X,edges,mesh.cutoff(X))
    loss=lambda q:np.sqrt(max(0.,1.-np.sqrt(q)@w))
    return dict(seed=row['seed'],case=row['case'],n=row['n'],bound=h,res=dict(c=loss(q),matched=loss(mesh.dephased(X,edges)),quad=row['res']['quad'],dual=row['res']['dual'],old=row['res']['mesh']))
def report(y):
    print('Mesh policy',y['policy'],'development estimates',y['finalists'])
    for stress in [False,True]:
        w=[r for r in y['rows'] if r['case'].startswith('sign')==stress]
        print('stress' if stress else 'ordinary',len(w),'bound',np.mean([r['bound'] for r in w]))
        for k in w[0]['res']:print(k,average(w,k),*comp(w,'c',k))
def main():
    if '--read' in sys.argv:return report(study.read('tune_mesh.json'))
    dev=study.read('development.json')[::6];testrows=study.read('mesh_results.json')
    with ProcessPoolExecutor(7) as pool:
        h=np.stack(list(pool.map(first_stage,dev))).mean(0)
        grid=[calibrate.ROT[i] for i in np.argsort(h)[:12]]
        scores=np.mean(list(pool.map(shortlist,[(r,grid) for r in dev])),axis=0)
        best=grid[np.argmin(scores[:,0])]
        result=list(pool.map(test,[(r,best) for r in testrows],chunksize=3))
    deph=study.read('dephase_check.json')['mesh']
    for x,z in zip(result,deph['rows'],strict=True):
        assert x['seed']==z['seed']
        x['res']['deph']=z['res']['stochastic']
    out=dict(policy=best,screen=h.tolist(),finalists=list(zip(grid,scores.tolist())),rows=result)
    report(out)
    if '--save' in sys.argv:Path('tune_mesh.json').write_text(json.dumps(out))
    else:
        ref=study.read('tune_mesh.json')
        assert list(best)==ref['policy']
        assert max(abs(r['res']['c']-s['res']['c']) for r,s in zip(result,ref['rows'],strict=True))<1e-9
if __name__=='__main__':main()
