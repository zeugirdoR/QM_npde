"""Fixed-budget multi-row inference. Freeze parameters before held-out scoring."""
from alternating import *
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import xc_data as ds,model,droplet,os
from scipy.stats import t
B=65536
def records(dev):
    seen=defaultdict(int)
    for r in ds.jobs('dev' if dev else 'main',True):
        if r['d']*r['b']!=12:continue
        k=r['case'],r['n'];seen[k]+=1
        if seen[k]>(4 if dev else 16):continue
        yield dict(r,part='calibration' if dev else 'heldout',seed=r['seed']+(1451370994424 if dev else 1656416479244))
def unique():
    prior=set(json.loads(Path('xc_excluded.json').read_text()))
    for part in ['main','dev','repeat']:
        for r in ds.jobs(part,True):
            for offset in [0,214076390700,341195503515,8636441032,851370994424,956416479244]:prior.add(r['seed']+offset)
    seeds=[q['seed'] for v in [True,False] for q in records(v)]
    assert len(seeds)==len(set(seeds))==348 and not set(seeds)&prior
    print('Unique datasets',len(seeds))
def opt(P,Q,W,nd):
    delta=Q-P
    def deriv(l):return np.sum(W*delta/np.sqrt(np.maximum(1e-35,P+l*delta)))
    def loss(l):return 4*(1-np.sum(W*np.sqrt(np.maximum(0.,blend(P,Q,l))))/nd)
    if deriv(0)<=0:l=0.
    elif deriv(1)>=0:l=1.
    else:
        a,b=0.,1.
        for _ in range(29):
            m=(a+b)/2
            if deriv(m)>0:a=m
            else:b=m
        l=(a+b)/2
    return [float(loss(l)),float(l),float(loss(1.))]
def interval(rows,k,b,I=False):
    vals=defaultdict(list)
    for r in rows:
        a,c=r['res'][k],r['res'][b];vals[r['case'],r['n']].append(4*(a*a-c*c) if I else a-c)
    x=np.array(list(vals.values()));v=x.var(axis=1,ddof=1)/x.shape[1];mu=x.mean()
    if v.sum()<1.e-34:return np.full(3,mu)
    e=t.ppf(.975,v.sum()**2/(np.sum(v*v)/ (x.shape[1]-1)))*np.sqrt(v.sum())/len(x)
    return np.array([mu,mu-e,mu+e])
def avg(rows,key):return float(np.mean([r['res'][key] for r in rows]))
def rules():
    for g in [2,4]:
        for a in [.24,.42,.65,.95,1.3,1.57]:
            for u in [0.,1.,3.]:
                for mode in ['vertical_pi','vertical_half']:yield Rule(mode,g,a,u,0.)
                for c in [.08,.35,1.]:
                    for mode in ['pi','half','deph']:yield Rule(mode,g,a,u,c)
    for mode in ['pair','perm','walk']:
        for a in [.01,.04,.10,.2,.35,.5,.75,1.]:
            for u in [0.,1.,3.]:
                if mode!='pair' or a<=.5:yield Rule(mode,2 if mode=='pair' else 8,a,u)
def name(s):
    if s.mode in ('pair','perm','walk'):return s.mode
    return ('coh' if s.mode in ('pi','half') else 'row' if s.mode.startswith('vertical') else s.mode)+str(s.g)
def prep(r):
    grid,X,W=ds.data(r)
    ids=grid.labels(X).astype(np.int32)
    p=np.bincount(ids,minlength=grid.M)/len(ids)
    return grid,X,ids,p,W.mean(0)
def data(ids,r,iid):
    return group_input(ids,B,r['seed']+155819,iid)
def freq(grid,s,rows,sd):
    z=run(grid,s,rows.reshape(-1,s.g),sd)
    return np.bincount(z.ravel(),minlength=grid.M).astype(np.int32)
def train(args):
    r,iid=args;grid,X,ids,p,w=prep(r);rows=data(ids,r,iid)
    samples=np.array([freq(grid,s,rows,r['seed']+1390259) for s in rules()])
    return (r['n'],p,w,samples)
def freeze(cal):
    policy={};grid={}
    for n in ds.SIZES:
        selected=[r for r in cal if r[0]==n]
        P=np.concatenate([r[1] for r in selected]);W=np.concatenate([r[2] for r in selected])
        choice=defaultdict(list);allc=[]
        for j,s in enumerate(rules()):
            Q=np.concatenate([r[3][j] for r in selected])/B
            v,l,full=opt(P,Q,W,len(selected));dd=asdict(s)
            allc.append([dd,v,l,full])
            k=name(s)
            choice[k].append([v,dd,l])
            if k in ['coh4','row4','deph4','pair','perm','walk']:
                choice['active_'+k].append([full,dd,1.])
        c={k:min(lst,key=lambda a:a[0])[1:] for k,lst in choice.items()}
        for key in ['coh','deph','row']:
            c[key+'_best']=min((v for g in (2,4) for v in choice[key+str(g)]),key=lambda a:a[0])[1:]
        for g in (2,4):
            s,l=c['coh'+str(g)]
            for mode in ['mid','deph','cut','none','row']:
                spec=dict(s,mode=mode+('_half' if mode in ('mid','cut') and s['mode']=='half' else ''))
                if mode=='row':spec=dict(s,c=0.,mode='vertical_'+s['mode'])
                c['same_'+mode+str(g)]=[spec,l]
        for mode in ['pi','deph','cut','none']:c['strong_'+mode]=[asdict(Rule(mode,4,1.3,0.,.5)),1.]
        policy[str(n)]=c;grid[str(n)]=allc
    return dict(policy=policy,grid=grid)
def test(args):
    r,c,iid=args;grid,X,ids,p,w=prep(r);rows=data(ids,r,iid)
    res={'hist':p,'pilot':model.pilot(grid,X)[1],'spectral':droplet.spectral(grid,X)}
    active={};memo={}
    for key,(d,l) in c.items():
        s=Rule(**d)
        if s not in memo:memo[s]=freq(grid,s,rows,r['seed']+1390259)/B
        res[key]=blend(p,memo[s],l);active[key]=float(score(memo[s],w))
    assert all(abs(q.sum()-1)<1e-11 and q.min()>=0 for q in res.values())
    return dict(r,iid=iid,res={k:float(score(q,w)) for k,q in res.items()},raw=active)
def show(db):
    for n,c in db['policy'].items():
        for k,(s,l) in c.items():print(n,k,s,round(l,7))
    for sig in [False,True]:
        w=[r for r in db['rows'] if r['case'].startswith('sign')==sig]
        for n in [0,*ds.SIZES]:
            rows=[r for r in w if not n or r['n']==n]
            for k in rows[0]['res']:
                print('signed' if sig else 'ordinary',n,k,len(rows),'%.9f'%avg(rows,k),interval(rows,'coh4',k),interval(rows,'coh4',k,True))
def study():
    unique();start=time.time()
    with ProcessPoolExecutor(int(os.environ.get('ALT_WORKERS','11'))) as pool:
        for iid in [False]:
            stem='alt_study';calf=Path(stem+'_cal.json');f=Path(stem+'.json')
            if '--read' in sys.argv:show(json.loads(f.read_text()));continue
            if '--frozen' in sys.argv:db=json.loads(calf.read_text())
            else:
                cal=[]
                for j,w in enumerate(pool.map(train,((r,iid) for r in records(True)))):
                    cal.append(w)
                    if (j+1)%5==0:print(stem,'development',j+1,round(time.time()-start,1),flush=True)
                db=freeze(cal);del cal
                if '--save' in sys.argv:calf.write_text(json.dumps(db))
                print(stem,'parameters frozen',round(time.time()-start,1),flush=True)
            out=[]
            for j,r in enumerate(pool.map(test,((r,db['policy'][str(r['n'])],iid) for r in records(False)))):
                out.append(r)
                if (j+1)%24==0:print(stem,'heldout',j+1,round(time.time()-start,1),flush=True)
            db['rows']=out
            if '--save' in sys.argv:f.write_text(json.dumps(db))
            else:
                ref=json.loads(f.read_text())
                for a,b in zip(out,ref['rows'],strict=True):
                    assert a['seed']==b['seed'] and max(abs(b['res'][k]-v) for k,v in a['res'].items())<1e-8
            show(db)
if __name__=='__main__':study()
