"""Independent replication and a second, wider calibration grid with a symmetric readout."""
from twin_study import *
from twin_summary import read
from math import prod
GG=np.array([1.,4.,8.,16.,32.,64.]);KK=np.array([-1.,.25,1.]);FF=np.array([0.,.125,.25,.5,1.])
def fresh(dev):
    for r in records(dev):
        if not r['case'].startswith('sign'):yield dict(r,seed=r['seed']+(1247150135517 if dev else 1516731685279))
def menu():
    for tau in [.035,.1,.35,1.25,4.]:
        yield 'local',Rule('local',0.,1,tau)
        yield 'linear',Rule('linear',0.,1,tau)
        for gamma in [pi/8,pi/4]:
            for L in (2,4):
                for mode in MODES:
                    yield mode,Rule(mode,gamma,L,tau)
                yield 'analytic',Rule('deph',gamma,L,tau)
def learn(r):
    grid,X,W=ds.data(r);src=encode(grid,X);w=W.mean(0);res=[]
    for key,s in menu():
        z=dephased_means(src,s) if key=='analytic' else signal(src,s,SHOTS,seed(r))
        gains=np.clip(GG[:,None,None]*(z[0]-KK[:,None]*z[1]),0.,1.)
        q=output(src,gains)
        res.append(np.stack([4*(1-np.sqrt((1-f)*src[3]+f*q)@w) for f in FF],axis=-1))
    return r['n'],np.array(res)
def select(cal):
    out={}
    for n in ds.SIZES:
        a=np.mean([v for k,v in cal if k==n],axis=0)
        c=defaultdict(list)
        for (key,s),v in zip(menu(),a,strict=True):
            for i,j,k in np.ndindex(v.shape):
                r=asdict(replace(s,gain=float(GG[i]),penalty=float(KK[j]),blend=float(FF[k])))
                c['blend_'+key].append([v[i,j,k],r])
                if k==len(FF)-1:
                    c[key].append([v[i,j,k],r])
                    if KK[j]>0:c['signed_'+key].append([v[i,j,k],r])
        out[str(n)]={k:min(w,key=lambda a:a[0])[1] for k,w in c.items()}
    return out
def evaluate_new(args):
    r,pol=args;grid,X,W=ds.data(r);src=encode(grid,X);w=W.mean(0)
    result={'pilot':src[3],'spectral':droplet.spectral(grid,X)}
    choices={**pol,**{'rep_'+k:asdict(fitted(r['n'],k)) for k in ['coh','cut','deph','bridge','local','blend_coh','blend_local','no_mix']}}
    for key,d in choices.items():
        s=Rule(**d)
        z=dephased_means(src,s) if key.endswith('analytic') else signal(src,s,SHOTS,seed(r))
        result[key]=decode(src,s,z)
    return dict(r,res={k:score(p,w) for k,p in result.items()})
def report(db):
    sets=[list(records(True)),list(records(False)),list(fresh(True)),list(fresh(False))]
    ids=[r['seed'] for rr in sets for r in rr]
    assert len(ids)==len(set(ids))==648
    assert [r['seed'] for r in db['rows']]==[r['seed'] for r in fresh(False)]
    for n,pol in db['policy'].items():
        for k in ['coh','deph','bridge','cut','analytic','local','blend_coh','blend_local']:print(n,k,pol[k])
    w=db['rows']
    for k in w[0]['res']:print('mean',k,avg(w,k))
    for a,b in [('blend_coh','blend_analytic'),('blend_coh','blend_deph'),('rep_blend_coh','blend_analytic'),('rep_blend_coh','spectral'),('coh','deph'),('coh','analytic'),('coh','bridge'),('coh','cut'),('coh','local'),('coh','pilot'),('coh','spectral'),('signed_coh','signed_deph'),('blend_coh','blend_local'),('blend_coh','spectral'),('rep_coh','rep_deph'),('rep_coh','rep_bridge'),('rep_coh','rep_cut'),('rep_coh','rep_local'),('rep_coh','rep_no_mix'),('rep_coh','spectral'),('rep_blend_coh','rep_blend_local')]:
        print('paired',a,b,interval(w,a,b))
if __name__=='__main__':
    f=Path('twin_follow.json');st=time.time()
    if '--read' in sys.argv:report(read('follow'))
    else:
        with ProcessPoolExecutor(int(os.environ.get('TWIN_WORKERS','11'))) as pool:
            c=select(list(pool.map(learn,fresh(True))))
            print('frozen',round(time.time()-st,2),flush=True)
            w=list(pool.map(evaluate_new,((r,c[str(r['n'])]) for r in fresh(False))))
        db=dict(policy=c,rows=w)
        if '--save' in sys.argv:f.write_text(json.dumps(db))
        else:
            for r,v in zip(w,read('follow')['rows'],strict=True):
                assert r['seed']==v['seed'] and max(abs(r['res'][k]-v['res'][k]) for k in r['res'])<1e-8
        report(db)
