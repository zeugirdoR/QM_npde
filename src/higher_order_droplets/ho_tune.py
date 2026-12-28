"""All selection uses separate development sets. The loss is 4 H squared."""
from ho_models import *
import il_data as ds,json,sys,time
from concurrent.futures import ProcessPoolExecutor
axis=np.array([0.,.0005,.001,.002,.004,.008,.012,.02,.03,.04,.05,.06,.07,.08,.09,.10,.12,.14,.16,.18,.2,.24,.30,.4,.6])
signed=np.r_[axis,-axis[1:]]
keys=['echo','random_opt','deph_opt','cubic_opt','quartic_opt','tri','neutral_opt','tri_deph_opt','tri2_opt','tri3_opt']
nonneg=['random_opt','deph_opt','neutral_opt','tri_deph_opt','tri2_opt']
def tune(row):
    g,X,W,folds=ds.data(row);w=W.mean(0)
    q={k:np.zeros((len(axis if k in nonneg else signed),g.M)) for k in keys}
    n=len(axis)
    for v in folds:
        C=il.Joint(hm.history(v,il.P))
        p=echo_poly(C);u=tri_poly(C)
        q['cubic_opt']+=positive(power(signed,3)@p[:3]);q['quartic_opt']+=positive(power(signed,4)@p)
        q['tri2_opt']+=positive(u[0]+axis[:,None]**2*u[1])
        q['tri3_opt']+=positive(u[0]+signed[:,None]**2*u[1]+signed[:,None]**3*u[2])
        for i,t in enumerate(axis):
            j=i+n-1 if i else i
            a=run(C,echo(t));b=run(C,echo(-t)) if i else a
            q['echo'][i]+=a;q['random_opt'][i]+=(a+b)/2
            if i:q['echo'][j]+=b
            q['deph_opt'][i]+=run(C,echo(t),True)
            x,y=tri_laws(C,t) if i else (a,a)
            q['tri'][i]+=x;q['neutral_opt'][i]+=(x+y)/2
            if i:q['tri'][j]+=y
            q['tri_deph_opt'][i]+=run(C,tri(t,(1,1,1)),True)
    for k,z in q.items():
        z/=len(folds)
        assert np.max(abs(z.sum(1)-1.))<1e-10 and z.min()>=0.
    return {k:4*np.maximum(0.,1-np.sqrt(z)@w) for k,z in q.items()}
def choose(db):
    result={}
    for k in keys:
        grid=axis if k in nonneg else signed
        v=db[k].mean(0);i=v.argmin()
        result[k]=float(grid[i])
        print(k,'t',grid[i],'I',v[i],'delta vs zero',v[i]-v[0],flush=True)
    for k,c in [('echo','random_opt'),('tri','neutral_opt')]:
        base=db[c].mean(0);x=db[k].mean(0);u=x-np.r_[base,base[1:]]
        eligible=np.flatnonzero((x<=x[0])&(signed!=0))
        valid=eligible[np.argmin(u[eligible])] if len(eligible) else 0
        i=u.argmin()
        print(k,'largest matched improvement (unconstrained)',signed[i],u[i],'vs off',x[i]-x[0],'best with I<=off',signed[valid],u[valid],flush=True)
        result[k+'_safe']=float(signed[valid]);result[k+'_gap']=float(signed[i])
    return result
if __name__=='__main__':
    rows=study.read('development.json')[::6]
    assert len(rows)==96 and not any(r['case'].startswith('sign') for r in rows)
    if '--read' in sys.argv:db=np.load('ho_dev.npz')
    else:
        start=time.perf_counter();results=[]
        with ProcessPoolExecutor(10) as pool:
            for r in pool.map(tune,rows,chunksize=1):
                results.append(r)
                if len(results)%16==0:print(len(results),'time',round(time.perf_counter()-start,1),flush=True)
        db={k:np.stack([r[k] for r in results]) for k in keys}
    cfg=choose(db)
    if '--save' in sys.argv:
        Path('ho_policy.json').write_text(json.dumps(cfg,indent=2));np.savez_compressed('ho_dev.npz',**db)
    else:
        assert cfg==study.read('ho_policy.json')
        for k in db:np.testing.assert_allclose(db[k],np.load('ho_dev.npz')[k],atol=1e-9,rtol=0)
