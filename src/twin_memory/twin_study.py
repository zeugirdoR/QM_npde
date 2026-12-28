"""Fixed-budget multi-row inference. Freeze parameters before held-out scoring."""
from twin import *
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import xc_data as ds,model,droplet,os
from scipy.stats import t
SHOTS=32
def records(dev):
    seen=defaultdict(int)
    for r in ds.jobs('dev' if dev else 'main',True):
        if r['d']*r['b']!=12:continue
        k=r['case'],r['n'];seen[k]+=1
        if seen[k]>(4 if dev else 16):continue
        yield dict(r,part='calibration' if dev else 'heldout',seed=r['seed']+(3159456130482 if dev else 3670651243137))
def unique():
    prior=set(json.loads(Path('xc_excluded.json').read_text()))
    for part in ['main','dev','repeat']:
        for r in ds.jobs(part,True):
            for offset in [0,214076390700,341195503515,8636441032,851370994424,956416479244,1451370994424,1656416479244,2190367641371,2441324179702]:prior.add(r['seed']+offset)
    seeds=[q['seed'] for v in [True,False] for q in records(v)]
    assert len(seeds)==len(set(seeds))==348 and not set(seeds)&prior
    print('Unique datasets',len(seeds))
def interval(rows,k,b,I=False):
    vals=defaultdict(list)
    for r in rows:
        a,c=r['res'][k],r['res'][b];vals[r['case'],r['n']].append(4*(a*a-c*c) if I else a-c)
    x=np.array(list(vals.values()));v=x.var(axis=1,ddof=1)/x.shape[1];mu=x.mean()
    if v.sum()<1.e-34:return np.full(3,mu)
    e=t.ppf(.975,v.sum()**2/(np.sum(v*v)/ (x.shape[1]-1)))*np.sqrt(v.sum())/len(x)
    return np.array([mu,mu-e,mu+e])
def avg(rows,key):return float(np.mean([r['res'][key] for r in rows]))
G=np.array([1.,2.,4.,8.]);K=np.array([.25,.625,1.]);F=np.array([0.,.125,.25,.5,1.])
def settings():
    for tau in (.35,1.25,4.):
        yield 'local',Rule('local',0.,1,tau)
        yield 'linear',Rule('linear',0.,1,tau)
        for gamma in (pi/8,pi/4):
            yield 'one',Rule('coh',gamma,1,tau)
            for L in (2,4):
                for mode in MODES:
                    yield mode,Rule(mode,gamma,L,tau)
                yield 'raw',Rule('coh',gamma,L,tau,False)
                yield 'long',Rule('coh',gamma,L,tau,extended=True)
                yield 'long_deph',Rule('deph',gamma,L,tau,extended=True)
def assess(src,s,z,w):
    gains=np.clip(G[:,None,None]*(z[0]-K[:,None]*z[1]),0.,1.)
    mass=output(src,gains)
    losses=np.empty((len(G),len(K),len(F)))
    for j,f in enumerate(F):
        q=(1.-f)*src[3]+f*mass
        losses[:,:,j]=4*(1-np.sqrt(q)@w)
    return losses
def seed(r):return r['seed']+658341
def train(r):
    grid,X,W=ds.data(r);src=encode(grid,X);w=W.mean(0)
    losses=np.asarray([assess(src,s,signal(src,s,SHOTS,seed(r)),w) for _,s in settings()])
    return r['n'],losses
def freeze(cal):
    rules=list(settings());policy={};saved={}
    for n in ds.SIZES:
        losses=np.mean([v for k,v in cal if k==n],axis=0)
        choices=defaultdict(list);grid=[]
        for (key,s),v in zip(rules,losses,strict=True):
            grid.append([key,asdict(s),v.tolist()])
            for i,g in enumerate(G):
                for j,pen in enumerate(K):
                    for k,f in enumerate(F):
                        q=asdict(replace(s,gain=float(g),penalty=float(pen),blend=float(f)))
                        val=float(v[i,j,k])
                        choices['blend_'+key].append((val,q))
                        if f==1:
                            choices[key].append((val,q))
                            if key=='coh' and pen==1:choices['contrast'].append((val,q))
                            if key=='coh':choices['round'+str(s.L)].append((val,q))
        c={key:min(values,key=lambda pair:pair[0])[1] for key,values in choices.items()}
        for mode in ('cut','bridge','deph'):c['same_'+mode]=dict(c['coh'],mode=mode)
        c['no_mix']=dict(c['coh'],gamma=0.)
        c['no_mix_exact']=dict(c['coh'],gamma=0.,mode='local')
        c['no_align']=dict(c['coh'],compensate=False)
        c['same_one']=dict(c['coh'],L=1)
        c['wide8']=dict(c['coh'],width=8)
        c['wide8_deph']=dict(c['deph'],width=8)
        c['wide_long']=dict(c['long'],width=8)
        policy[str(n)]=c;saved[str(n)]=grid
    return dict(policy=policy,grid=saved)
def score(q,w):return float(np.sqrt(max(0.,1.-np.sqrt(q)@w)))
def evaluate(r,policy):
    grid,X,W=ds.data(r);src=encode(grid,X);w=W.mean(0)
    result={'pilot':src[3],'spectral':droplet.spectral(grid,X),'hist':grid.counts(X)/len(X)}
    cache={}
    def value(s,shots):
        key=replace(s,penalty=0.,gain=0.,blend=0.),shots
        if key not in cache:cache[key]=signal(src,s,shots,seed(r))
        return decode(src,s,cache[key])
    for key,sp in policy.items():
        s=Rule(**sp)
        result[key]=value(s,SHOTS)
        if key in ['coh','same_deph','same_cut','same_bridge','deph','bridge','cut','long','wide8','contrast']:
            result['exact_'+key]=value(s,0)
    assert all(abs(q.sum()-1)<1e-10 and q.min()>=0 for q in result.values())
    return dict(r,res={k:score(q,w) for k,q in result.items()})
def job(args):return evaluate(*args)
def study():
    unique();start=time.time();calf=Path('twin_cal.json');f=Path('twin_test.json')
    print(len(list(settings())),'pulse settings',flush=True)
    with ProcessPoolExecutor(int(os.environ.get('TWIN_WORKERS','11'))) as pool:
        if '--frozen' in sys.argv:db=json.loads(calf.read_text())
        else:
            cal=[]
            for j,w in enumerate(pool.map(train,records(True))):
                cal.append(w)
                if (j+1)%10==0:print('development',j+1,round(time.time()-start,1),flush=True)
            db=freeze(cal);del cal
            if '--save' in sys.argv:calf.write_text(json.dumps(db))
            print('parameters frozen',round(time.time()-start,1),flush=True)
        out=[]
        for j,r in enumerate(pool.map(job,((r,db['policy'][str(r['n'])]) for r in records(False)))):
            out.append(r)
            if (j+1)%24==0:print('heldout',j+1,round(time.time()-start,1),flush=True)
        if '--save' in sys.argv:f.write_text(json.dumps(out))
        else:
            ref=json.loads(f.read_text())
            for a,b in zip(out,ref,strict=True):
                assert a['seed']==b['seed'] and max(abs(b['res'][k]-v) for k,v in a['res'].items())<1e-8
if __name__=='__main__':study()
