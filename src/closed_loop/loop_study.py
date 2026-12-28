"""Fixed-budget multi-row inference. Freeze parameters before held-out scoring."""
from closed import *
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
        yield dict(r,part='calibration' if dev else 'heldout',seed=r['seed']+(2190367641371 if dev else 2441324179702))
def unique():
    prior=set(json.loads(Path('xc_excluded.json').read_text()))
    for part in ['main','dev','repeat']:
        for r in ds.jobs(part,True):
            for offset in [0,214076390700,341195503515,8636441032,851370994424,956416479244,1451370994424,1656416479244]:prior.add(r['seed']+offset)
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
        for a in [.22,.42,.62,pi/4,1.05]:
            for u in [0.,3.,12.]:
                for L in [1,2,3]:
                    for phi in [pi/4,pi/2,pi]:
                        yield Rule('coh',g,a,u,phi,L)
                        if L>1:yield Rule('cut',g,a,u,phi,L)
                    yield Rule('deph',g,a,u,pi/2,L)
                    if L>1:yield Rule('mid',g,a,u,pi/2,L)
        for a in [.02,.06,.12,.22,.35,.5,.8,1.]:
            for u in [0.,3.,12.]:yield Rule('swap',g,a,u)
    for a in [.02,.06,.12,.22,.35,.5,.8,1.]:yield Rule('shuffle',8,a,0.)
def name(s):return s.mode+str(s.g)
def prep(r):
    grid,X,W=ds.data(r)
    ids=grid.labels(X).astype(np.int32)
    p=np.bincount(ids,minlength=grid.M)/len(ids)
    return grid,X,ids,p,W.mean(0)
def data(ids,r):return grouped(ids,B,r['seed']+155819)
def freq(grid,s,rows,sd):
    z=run(grid,s,rows.reshape(-1,s.g),sd)
    return np.bincount(z.ravel(),minlength=grid.M).astype(np.int32)
def train(r):
    grid,X,ids,p,w=prep(r);rows=data(ids,r)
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
            choice['active_'+k].append([full,dd,1.])
            if s.mode=='coh':choice['L%d_g%d'%(s.L,s.g)].append([v,dd,l])
        c={k:min(lst,key=lambda a:a[0])[1:] for k,lst in choice.items()}
        for key in ['coh','deph','cut','mid','swap']:
            c[key+'_best']=min((v for g in (2,4) for v in choice[key+str(g)]),key=lambda a:a[0])[1:]
        for g in (2,4):
            for ref in ['coh'+str(g),'L3_g'+str(g)]:
                s,l=c[ref]
                prefix='same_' if ref.startswith('coh') else 'L3_'
                for mode in ['mid','deph','cut','open']:
                    c[prefix+mode+str(g)]=[dict(s,mode=mode),l]
        policy[str(n)]=c;grid[str(n)]=allc
    return dict(policy=policy,grid=grid)
def repair(grid,q,p):
    """Transport excess cell mass to deficient bins, holding other coordinates fixed."""
    for j in range(grid.d):
        old=q.reshape(-1,grid.B,grid.B**j)
        target=p.reshape(old.shape).sum((0,2));v=old.sum((0,2))
        over=np.maximum(v-target,0.);need=np.maximum(target-v,0.)
        if need.sum()<1.e-15:continue
        frac=np.divide(over,v,out=np.zeros_like(v),where=v>0)
        rem=old*frac[None,:,None]
        q=((old-rem)+rem.sum(1,keepdims=True)*(need/need.sum())[None,:,None]).ravel()
    return q
def marginal_error(grid,p,q):
    return max(float(np.max(abs((p-q).reshape(-1,grid.B,grid.B**j).sum((0,2))))) for j in range(grid.d))
def test(args):
    r,c=args;grid,X,ids,p,w=prep(r);rows=data(ids,r)
    pilot=model.pilot(grid,X)[1];spec=droplet.spectral(grid,X)
    res={'hist':p,'pilot':pilot,'spectral':spec,'balanced_pilot':repair(grid,pilot,p),'balanced_spectral':repair(grid,spec,p)}
    memo={};raw={}
    for key,(d,l) in c.items():
        if r['case'].startswith('sign') and key not in ('coh2','deph2','cut2','mid2','swap2','same_cut2','same_mid2','same_deph2','active_coh2'):continue
        s=Rule(**d)
        if s not in memo:memo[s]=freq(grid,s,rows,r['seed']+1390259)/B
        res[key]=blend(p,memo[s],l);raw[key]=float(score(memo[s],w))
    assert all(abs(q.sum()-1)<1.e-10 and q.min()>=-1.e-14 for q in res.values())
    err=max(marginal_error(grid,p,q) for k,q in res.items() if k not in ['pilot','spectral'])
    assert err<1.e-10
    return dict(r,res={k:float(score(q,w)) for k,q in res.items()},raw=raw,max_marginal_error=err)
def study():
    unique();start=time.time();calf=Path('loop_cal.json');f=Path('loop_test.json')
    print('Candidates per n',len(list(rules())),flush=True)
    with ProcessPoolExecutor(int(os.environ.get('LOOP_WORKERS','13'))) as pool:
        if '--frozen' in sys.argv:db=json.loads(calf.read_text())
        else:
            cal=[]
            for j,w in enumerate(pool.map(train,records(True))):
                cal.append(w)
                if (j+1)%5==0:print('development',j+1,round(time.time()-start,1),flush=True)
            db=freeze(cal);del cal
            if '--save' in sys.argv:calf.write_text(json.dumps(db))
            print('parameters frozen',round(time.time()-start,1),flush=True)
        out=[]
        for j,r in enumerate(pool.map(test,((r,db['policy'][str(r['n'])]) for r in records(False)))):
            out.append(r)
            if (j+1)%24==0:print('heldout',j+1,round(time.time()-start,1),flush=True)
        if '--save' in sys.argv:f.write_text(json.dumps(out))
        else:
            ref=json.loads(f.read_text())
            for a,b in zip(out,ref,strict=True):
                assert a['seed']==b['seed'] and max(abs(b['res'][k]-v) for k,v in a['res'].items())<1e-8
        print('largest marginal error',max(q['max_marginal_error'] for q in out))
if __name__=='__main__':study()
