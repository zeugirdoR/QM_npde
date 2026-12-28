"""Distinguish decoder rank, untied edge response and the actually shared controls."""
import numpy as np,json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import readable as rd,read_tune,read_test,study,turns,pair_scale
def tangents(alpha,edges):
    n=len(alpha);D=1<<n;r=n+2*len(edges)
    # Differentiate prepared product and all independent gate angles exactly.
    v=np.zeros((r+1,D));v[0]=pair_scale.initial(alpha)
    for i in range(n):
        arr=v[i+1].reshape(-1,2,1<<i);s=v[0].reshape(-1,2,1<<i)
        arr[:,0]=-s[:,1];arr[:,1]=s[:,0]
    cursor=n+1
    for i,j,a,b in edges:
        Z=v.reshape(r+1,-1,2,1<<(j-i-1),2,1<<i)
        for h,(c,t,angle) in enumerate([(0,1,a),(1,0,b)]):
            x,y=Z[:cursor,:,c,:,0],Z[:cursor,:,t,:,1]
            pair_scale.rotate(x,y,angle)
            Z[cursor+h,:,c,:,0]=-y[0];Z[cursor+h,:,t,:,1]=x[0]
        cursor+=2
    psi=turns.walsh(v)
    w=turns.walsh(2*psi[1:]*psi[0])*np.sqrt(D)
    i,j=rd.upper(n)
    return w[:,np.r_[1<<np.arange(n),(1<<i)+(1<<j)]]
def rank(a):
    s=np.linalg.svd(a,compute_uv=False)
    return int((s>1.e-10).sum())
def job(row):
    f,_=read_tune.data(row);pol=read_test.policy()['net'];alpha,edges=f.circuit(pol)
    der=tangents(alpha,edges);n=f.n
    ds=np.array([der[n::2].sum(0),der[n+1::2].sum(0)])/(n-1)
    # Check independent prepared + gate directions by a central difference.
    h=1.e-5
    rng=np.random.default_rng(row['seed']);z=rng.normal(size=len(der));z/=np.linalg.norm(z)
    def pert(t):
        zt=t*z
        E=[(i,j,a+zt[n+2*k],b+zt[n+2*k+1]) for k,(i,j,a,b) in enumerate(edges)]
        return rd.moments(turns.walsh(pair_scale.evolve(alpha+zt[:n],E))**2)
    err=float(max(abs((pert(h)-pert(-h))/(2*h)-z@der)));assert err<2.e-8
    R=np.linalg.qr(f.map.T,mode='r').T
    return dict(case=row['case'],seed=row['seed'],n=row['n'],N=n,cap=len(R),
        read=rank(R),input=rank(der[:n]@R),edge=rank(der[n:]@R),untied=rank(der@R),
        tied=rank(ds@R),tied_inputs=rank(np.vstack((ds,der[:n]))@R),err=err)
def report(rows):
    print('Ranks at singular values >1e-10, medians by law')
    print('case N capacity decoder solo_inputs independent_edges all_untied shared_edges shared_plus_input')
    for name in sorted(set(r['case'] for r in rows)):
        x=[r for r in rows if r['case']==name]
        print(name,*[np.median([r[k] for r in x]) for k in ('N','cap','read','input','edge','untied','tied','tied_inputs')])
    print('max derivative check error',max(r['err'] for r in rows));print('peak',max(rows,key=lambda r:r['untied']))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('ranks.json'));sys.exit()
    data=study.read('read_results.json')
    jobs=[r for name,n in sorted(set((r['case'],r['n']) for r in data)) for r in [q for q in data if q['case']==name and q['n']==n][:3]]
    with ProcessPoolExecutor(5) as pool:rows=list(pool.map(job,jobs))
    report(rows)
    if '--save' in sys.argv:Path('ranks.json').write_text(json.dumps(rows))
    else:
        for r,v in zip(rows,study.read('ranks.json'),strict=True):assert r['seed']==v['seed'] and r['untied']==v['untied']
