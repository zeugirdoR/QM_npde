from tri import *
import xc_data as ds, droplet,sys,os,time
from study import interval
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
S=64
TAU=[.5,1.,2.5]; G=[.12,.35]; PHASE=[1.,2.25]
BASE=[.35,.5,.65,.8,.9,.975]; GAIN=[.125,.5,2.,8.]
def records(phase):
    offset={'dev':83121914058938,'test':88106582715783,'repeat':93753052764163}[phase]
    seen=defaultdict(int)
    for r in ds.jobs('dev' if phase=='dev' else 'main',True):
        if r['d']*r['b']!=12 or (phase=='repeat' and r['case'].startswith('sign')):continue
        k=r['case'],r['n'];seen[k]+=1
        if phase=='dev' and seen[k]>4:continue
        yield dict(r,part=phase,seed=r['seed']+offset)
def seed(r):return r['seed']+2937185
def mean(w,k):return float(np.mean([v['res'][k] for v in w]))
def H(q,wt):return float(np.sqrt(max(0.,1.-np.sqrt(q)@wt)))
def configs():
    for tau in TAU:
        yield 'agreement',Rule('direct',tau)
        for b in [-.5,.5,1.,2.]:
            yield 'power',Rule('direct',tau,beta=b)
            yield 'triple',Rule('direct',tau,extra=b)
            for e in [-1.,1.]:yield 'local',Rule('direct',tau,beta=b,extra=e)
        for tile in [False,True]:
            pre='all_' if tile else ''
            r=Rule(tau=tau,tiles=tile,width=8 if tile else 15)
            yield pre+'bare',replace(r,kind='bare')
            for g in G:
                for R in [1,2,3]:
                    s=replace(r,g=g,R=R)
                    for lam in PHASE:
                        v=replace(s,lam=lam)
                        if R==1:yield pre+'one',v
                        else:
                            for k in ['coh','ideal','product','cut']:yield pre+k,replace(v,kind=k)
                            if not tile:yield 'pair',replace(v,phase='f')
                    if R==1:continue
                    for k in ['deph','mix']:yield pre+k,replace(s,kind=k)
                    if not tile:yield 'zero',replace(s,lam=0.)
def options():
    return np.array(list(product(BASE,GAIN))).T
def train(row):
    g,X,W=ds.data(row);w=W.mean(0);src=source(g,X);ids=src[3];loss=[]
    base,gain=options();v=np.ones((len(base),g.M))
    cache={t:features(src,t) for t in TAU}
    for key,r in configs():
        z=score(src,r,S,seed(row),cache[r.tau]);v[:,ids]=cap(z,base,gain)
        q=walsh(v*src[1])**2;q/=q.sum(1,keepdims=True)
        loss.extend(4*(1-np.sqrt(q)@w))
    return row['n'],np.array(loss)
def freeze(rows):
    ans={};grid=[(k,replace(r,base=b,gain=a)) for k,r in configs() for b,a in product(BASE,GAIN)]
    for n in ds.SIZES:
        losses=np.mean([v for k,v in rows if k==n],axis=0);best={}
        for (key,r),v in zip(grid,losses,strict=True):
            keys=[key]
            if key in ['coh','all_coh']:keys.append(key+str(r.R))
            for k in keys:
                if k not in best or best[k][0]>v:best[k]=(v,r)
        p={k:asdict(r) for k,(v,r) in best.items()}
        for pre in ['','all_']:
            ref=p[pre+'coh']
            for k in ['deph','cut','ideal','bare','product','mix']:p[pre+'same_'+k]=dict(ref,kind=k)
            for k,w in [('one',dict(R=1)),('reverse',dict(lam=-ref['lam'])),('zero',dict(lam=0.)),('pair',dict(phase='f')),('uncentered',dict(phase='uncentered'))]:
                p[pre+'same_'+k]=dict(ref,**w)
        ans[str(n)]=p
    return ans
def evaluate(arg):
    row,policy=arg;g,X,W=ds.data(row);w=W.mean(0);src=source(g,X)
    res={'pilot':H(src[0],w),'spectral':H(droplet.spectral(g,X),w),'hist':H(g.counts(X)/len(X),w)}
    memo={};cache={t:features(src,t) for t in TAU}
    for k,d in policy.items():
        r=Rule(**d);param=replace(r,base=0,gain=1)
        if param not in memo:memo[param]=score(src,r,S,seed(row),cache[r.tau])
        q=decode(src,r,memo[param])
        assert abs(q.sum()-1.)<1e-11 and q.min()>=0.
        res[k]=H(q,w)
    return dict(row,res=res)
def read(name):return json.loads((HERE/('tri_'+name+'.json')).read_text())
def get(n='test',sign=False):return [r for r in read(n) if r['case'].startswith('sign')==sign]
def run_study():
    save='--save' in sys.argv;t=time.time()
    a=[r['seed'] for ph in ['dev','test','repeat'] for r in records(ph)]
    assert len(set(a))==len(a)==588
    with ProcessPoolExecutor(int(os.environ.get('TRI_WORKERS','13'))) as pool:
        v=list(pool.map(train,records('dev')));policy=freeze(v)
        if save:
            Path('tri_policy.json').write_text(json.dumps(policy,indent=1))
            Path('tri_cal.json').write_text(json.dumps([dict(r,loss=loss.tolist()) for r,(_,loss) in zip(records('dev'),v,strict=True)]))
        else:assert policy==read('policy')
        print('frozen',time.time()-t,flush=True)
        for phase in ['test','repeat']:
            w=list(pool.map(evaluate,[(r,policy[str(r['n'])]) for r in records(phase)]))
            if save:Path('tri_'+phase+'.json').write_text(json.dumps(w))
            else:
                for a,b in zip(w,read(phase),strict=True):
                    assert a['seed']==b['seed'] and max(abs(v-b['res'][k]) for k,v in a['res'].items())<1.e-8
            print(phase,len(w),time.time()-t,flush=True)
KEYS=['coh','coh2','coh3','one','pair','zero','ideal','deph','cut','mix','product','bare','agreement','local','power','triple','all_coh','all_one','all_deph','all_ideal','all_product','all_mix','all_cut']
def report():
    for n,h in read('policy').items():
        for k in KEYS:print(n,k,h[k])
    a,b=get(),get('repeat')
    for k in a[0]['res']:
        print(k,*['%.8f'%mean(x,k) for x in [a,b,a+b,get(sign=True)]],interval(a+b,'coh',k),sum(v['res']['coh']<v['res'][k] for v in a+b))
    for key in ['coh','all_coh','ideal','all_ideal']:
        for base in a[0]['res']:
            print('paired',key,base,interval(a+b,key,base),interval(a,key,base),interval(b,key,base))
if __name__=='__main__':
    if '--read' not in sys.argv:run_study()
    report()
