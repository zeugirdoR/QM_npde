from flow import *
import xc_data as ds, droplet,sys,os,time
from study import interval
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
S=64
TAU=[.5,1.,2.5]; G=[.12,.35,.6]; PHASE=[.75,2.25]
BASE=[.35,.5,.65,.8,.9,.975]; GAIN=[.125,.5,2.,8.]
def records(phase):
    offset={'dev':64126003276505,'test':68988770467425,'repeat':74571421985270}[phase]
    seen=defaultdict(int)
    for r in ds.jobs('dev' if phase=='dev' else 'main',True):
        if r['d']*r['b']!=12 or (phase=='repeat' and r['case'].startswith('sign')):continue
        k=r['case'],r['n'];seen[k]+=1
        if phase=='dev' and seen[k]>4:continue
        yield dict(r,part=phase,seed=r['seed']+offset)
def seed(r):return r['seed']+2371994
def mean(w,k):return float(np.mean([v['res'][k] for v in w]))
def H(q,wt):return float(np.sqrt(max(0.,1.-np.sqrt(q)@wt)))
def configs():
    for t in TAU:
        for k in ['agreement','bare']:yield k,Rule(k,t)
        for power in [-.5,.5,1.,2.]:yield 'local',Rule('local',t,power=power)
        for g in G:
            for k in ['deph','mix']:yield k,Rule(k,t,g)
            yield 'zero',Rule('coh',t,g,lam=0.)
            yield 'tree_deph',Rule('deph',t,g,layout='tree')
            yield 'butterfly_mix',Rule('mix',t,g,layout='butterfly')
            for l in PHASE:
                for k in ['coh','ideal','first','gap']:yield k,Rule(k,t,g,lam=l)
                yield 'tree',Rule('coh',t,g,lam=l,layout='tree')
                yield 'butterfly',Rule('ideal',t,g,lam=l,layout='butterfly')
def options(key,r):
    for b,k in product(BASE,GAIN):yield key,replace(r,base=b,gain=k)
    if key in ('coh','agreement','deph','bare','ideal','butterfly'):
        yield 'raw_'+key,replace(r,decoder='raw')
    if key in ('agreement','coh','deph'):
        for b,k,c in product([0.,.5,.8,1.],GAIN,[-1.,0.,1.]):yield 'clip_'+key,replace(r,base=b,gain=k,center=c,decoder='clip')
def project(z,rs):
    n=len(rs);b=np.array([r.base for k,r in rs]);a=np.array([r.gain for k,r in rs]);w=np.empty((n,len(z)))
    j=sum(r.decoder=='cap' for k,r in rs);w[:j]=cap(z,b[:j],a[:j])
    if n>j:
        w[j]=(1+z)*.5;j+=1
        if n>j:
            c=np.array([r.center for k,r in rs[j:]])
            w[j:]=np.clip(b[j:,None]+a[j:,None]*(z-c[:,None]*z.mean()),0,1)
    return w
def train(row):
    g,X,W=ds.data(row);w=W.mean(0);src=source(g,X);ids=src[-1];loss=[]
    for key,r in configs():
        z=score(angles(src,r),r,S,seed(row))
        rs=list(options(key,r));v=np.ones((len(rs),g.M))
        v[:,ids]=project(z,rs)
        q=walsh(v*src[1])**2;q/=q.sum(1,keepdims=True)
        loss.extend(4*(1-np.sqrt(q)@w))
    return row['n'],np.array(loss)
def freeze(rows):
    ans={};grid=[u for k,r in configs() for u in options(k,r)]
    for n in ds.SIZES:
        losses=np.mean([v for k,v in rows if k==n],axis=0);best={}
        for (key,r),v in zip(grid,losses,strict=True):
            if key not in best or best[key][0]>v:best[key]=(v,r)
        p={k:asdict(r) for k,(v,r) in best.items()}
        for k in ['deph','gap','ideal','bare','first','agreement','mix']:p['same_'+k]=dict(p['coh'],kind=k)
        for k,w in [('zero',dict(lam=0.)),('nozz',dict(d=0.)),('reverse',dict(lam=-p['coh']['lam'])),('dense',dict(kind='ideal',layout='butterfly'))]:
            p['same_'+k]=dict(p['coh'],**w)
        ans[str(n)]=p
    return ans
def evaluate(arg):
    row,policy=arg;g,X,W=ds.data(row);w=W.mean(0);src=source(g,X)
    res={'pilot':H(src[0],w),'spectral':H(droplet.spectral(g,X),w),'hist':H(g.counts(X)/len(X),w)}
    memo={}
    for k,d in policy.items():
        r=Rule(**d);param=replace(r,base=0,gain=1,center=0,decoder='cap')
        if param not in memo:memo[param]=score(angles(src,r),r,S,seed(row))
        q=decode(src,r,memo[param])
        assert abs(q.sum()-1.)<1e-11 and q.min()>=0.
        res[k]=H(q,w)
    return dict(row,res=res)
def read(name):return json.loads((HERE/('flow_'+name+'.json')).read_text())
def get(n='test',sign=False):return [r for r in read(n) if r['case'].startswith('sign')==sign]
def run_study():
    save='--save' in sys.argv;t=time.time()
    a=[r['seed'] for ph in ['dev','test','repeat'] for r in records(ph)]
    assert len(set(a))==len(a)==588
    with ProcessPoolExecutor(int(os.environ.get('FLOW_WORKERS','11'))) as pool:
        v=list(pool.map(train,records('dev')));policy=freeze(v)
        if save:
            Path('flow_policy.json').write_text(json.dumps(policy,indent=1))
            Path('flow_cal.json').write_text(json.dumps([dict(r,loss=loss.tolist()) for r,(_,loss) in zip(records('dev'),v,strict=True)]))
        else:assert policy==read('policy')
        print('frozen',time.time()-t,flush=True)
        for phase in ['test','repeat']:
            w=list(pool.map(evaluate,[(r,policy[str(r['n'])]) for r in records(phase)]))
            if save:Path('flow_'+phase+'.json').write_text(json.dumps(w))
            else:
                for a,b in zip(w,read(phase),strict=True):
                    assert a['seed']==b['seed'] and max(abs(v-b['res'][k]) for k,v in a['res'].items())<1.e-8
            print(phase,len(w),time.time()-t,flush=True)
KEYS=['coh','deph','gap','zero','tree','tree_deph','bare','agreement','local','ideal','first','butterfly','butterfly_mix','clip_agreement']
def report():
    for n,h in read('policy').items():
        for k in KEYS:print(n,k,h[k])
    a,b=get(),get('repeat')
    for k in a[0]['res']:
        print(k,*['%.7f'%mean(x,k) for x in [a,b,a+b,get(sign=True)]],interval(a+b,'coh',k),sum(v['res']['coh']<v['res'][k] for v in a+b))
    for key in ['coh','tree','ideal','butterfly','clip_coh','raw_coh']:
        for base in ['deph','gap','zero','agreement','bare','local','mix','tree_deph','butterfly_mix','raw_deph','clip_deph','clip_agreement','raw_agreement']:
            print('paired',key,base,interval(a+b,key,base),interval(a,key,base),interval(b,key,base))
if __name__=='__main__':
    if '--read' not in sys.argv:run_study()
    report()
