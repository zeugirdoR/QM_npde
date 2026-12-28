from hyper import *
import xc_data as ds, droplet,sys,os,time
from study import interval
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
S=64
BASE=[0.,.5,.8,.95,1.]
GAIN=[.125,.5,2.,8.,32.]
TAU=[.4,1.,2.5]
PHASE=[pi/6,pi/3,pi/2]
def records(phase):
    offset={'dev':10449657648423,'test':12459451480177,'repeat':16483422583140}[phase]
    seen=defaultdict(int)
    for r in ds.jobs('dev' if phase=='dev' else 'main',True):
        if r['d']*r['b']!=12 or (phase=='repeat' and r['case'].startswith('sign')):continue
        k=r['case'],r['n'];seen[k]+=1
        if phase=='dev' and seen[k]>4:continue
        yield dict(r,part=phase,seed=r['seed']+offset)
def seed(r):return r['seed']+72033811
def mean(w,k):return float(np.mean([v['res'][k] for v in w]))
def H(q,wt):return float(np.sqrt(max(0.,1.-np.sqrt(q)@wt)))
def configs():
    for t in TAU:
        for key in ['pair','self']:yield Rule(key,t)
        for g in PHASE:
            for key in ['coh','ideal','random','hub']:
                yield Rule(key,t,g,g,graph='random' if key=='random' else 'structured')
        yield Rule('quartic',t,pi/2,pi/2)
    yield Rule('deph')
    yield Rule('constant',gain=0.)
def options(r):
    return [replace(r,base=b,gain=g) for b in BASE for g in ([0.] if r.method=='constant' else GAIN)]
def train(row):
    g,X,W=ds.data(row);w=W.mean(0);src=source(g,X);ids=src[-1];loss=[]
    for r in configs():
        z=score_modes(src,r,S,seed(row))
        rules=options(r);v=np.empty((len(rules),g.M))
        for a,s in enumerate(rules):v[a,ids]=np.clip(s.base+s.gain*z,0,1)
        v[:,0]=1.;p=walsh(v*src[1])**2;p/=p.sum(1,keepdims=True)
        loss.extend(4*(1-np.sqrt(p)@w))
    return row['n'],np.array(loss)
def freeze(rows):
    ans={};grid=[s for r in configs() for s in options(r)]
    for n in ds.SIZES:
        losses=np.mean([v for k,v in rows if k==n],axis=0);best={}
        for r,v in zip(grid,losses,strict=True):
            keys=[r.method]
            if r.base==0 and r.method in ['coh','ideal','deph','pair','self','quartic']:keys+=['only_'+r.method]
            if r.base==1 and r.method=='coh':keys+=['trim_coh']
            for k in keys:
                if k not in best or best[k][0]>v:best[k]=(v,r)
        policy={k:asdict(r) for k,(v,r) in best.items()}
        for k in ['deph','hub','ideal','quartic','random']:
            policy['same_'+k]=dict(policy['coh'],method=k,graph='random' if k=='random' else 'structured')
        ans[str(n)]=policy
    return ans
def evaluate(arg):
    row,policy=arg;g,X,W=ds.data(row);w=W.mean(0);src=source(g,X)
    res={'pilot':H(src[0],w),'spectral':H(droplet.spectral(g,X),w),'hist':H(g.counts(X)/len(X),w)}
    memo={}
    for k,d in policy.items():
        r=Rule(**d);param=replace(r,base=0,gain=1)
        if param not in memo:memo[param]=score_modes(src,r,S,seed(row))
        q=decode(src,r,memo[param])
        assert abs(q.sum()-1.)<1e-11 and q.min()>=0.
        res[k]=H(q,w)
    return dict(row,res=res)
def read(name):return json.loads((HERE/('hyper_'+name+'.json')).read_text())
def get(n='test',sign=False):return [r for r in read(n) if r['case'].startswith('sign')==sign]
def run_study():
    save='--save' in sys.argv;t=time.time()
    a=[r['seed'] for ph in ['dev','test','repeat'] for r in records(ph)]
    assert len(set(a))==len(a)==588
    with ProcessPoolExecutor(int(os.environ.get('HYPER_WORKERS','10'))) as pool:
        v=list(pool.map(train,records('dev')));policy=freeze(v)
        if save:
            Path('hyper_policy.json').write_text(json.dumps(policy,indent=1))
            Path('hyper_cal.json').write_text(json.dumps([dict(r,loss=loss.tolist()) for r,(_,loss) in zip(records('dev'),v,strict=True)]))
        else:assert policy==read('policy')
        print('frozen',time.time()-t,flush=True)
        for phase in ['test','repeat']:
            w=list(pool.map(evaluate,[(r,policy[str(r['n'])]) for r in records(phase)]))
            if save:Path('hyper_'+phase+'.json').write_text(json.dumps(w))
            else:
                for a,b in zip(w,read(phase),strict=True):
                    assert a['seed']==b['seed'] and max(abs(v-b['res'][k]) for k,v in a['res'].items())<1.e-8
            print(phase,len(w),time.time()-t,flush=True)
def report():
    for n,items in read('policy').items():
        for k in ['coh','ideal','deph','pair','only_coh','random','constant']:print(n,k,items[k])
    for name,w in [('test',get()),('repeat',get('repeat')),('both',get()+get('repeat')),('signed',get(sign=True))]:
        print(name,len(w))
        for k in w[0]['res']:print('mean',k,mean(w,k),*[mean([r for r in w if r['n']==n],k) for n in ds.SIZES])
        for key in ['coh','only_coh','ideal','random']:
            for k in w[0]['res']:
                print('paired',key,k,interval(w,key,k),sum(r['res'][key]<r['res'][k] for r in w))
        for j in sorted(set(r['case'] for r in w)):
            vals=[r for r in w if r['case']==j]
            print('family',j,*[(k,mean(vals,k)) for k in ['coh','deph','ideal','pair','pilot','spectral']])
if __name__=='__main__':
    if '--read' not in sys.argv:run_study()
    report()
