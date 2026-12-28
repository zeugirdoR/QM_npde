from guard import *
from guard_means import exact
import xc_data as ds, droplet,sys,os,time
from study import interval
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from guard_cone import moments
S=64
TAU=[.5,1.,2.5];PHASES=[(.7,.55),(1.07,1.18)]
DEPTH=[2,4]
MIX=[(a,b) for a,b in product([-.5,0.,.5],repeat=2) if a or b]
BASE=[0.,.5,.8,1.];GAIN=[.125,.5,2.,8.]
def records(phase):
    offset={'dev':31083734988621,'test':33370839904008,'repeat':39638382098143}[phase]
    seen=defaultdict(int)
    for r in ds.jobs('dev' if phase=='dev' else 'main',True):
        if r['d']*r['b']!=12 or (phase=='repeat' and r['case'].startswith('sign')):continue
        k=r['case'],r['n'];seen[k]+=1
        if phase=='dev' and seen[k]>4:continue
        yield dict(r,part=phase,seed=r['seed']+offset)
def seed(r):return r['seed']+1238175
def mean(w,k):return float(np.mean([v['res'][k] for v in w]))
def H(q,wt):return float(np.sqrt(max(0.,1.-np.sqrt(q)@wt)))
def configs():
    for t in TAU:
        for k in ['parity','bare','formula','deph','four']:yield Rule(k,t)
        for b,c in PHASES:
            for L in DEPTH:
                for k in ['coh','ideal','gaps','connected']:
                    yield Rule(k,t,b,c,L)
def options(r):
    for a,b in ([(0.,0.)] if r.method in ('parity','four') else ([(.5,0.),(-.5,0.)] if r.method=='formula' else MIX)):
        for h,k in product(BASE,GAIN):yield replace(r,power=a,joint=b,base=h,gain=k)
def prep(grid,X):
    v=source(grid,X)
    z=np.stack([fwht(grid.counts(u).astype(float))/np.sqrt(len(u)) for u in np.array_split(X,4)],axis=1)
    z[0]=0.
    return v,z[v[-1]]
def sig(src,z,r,sd):
    if r.method=='four':
        u=np.sin(np.arctan(z/r.tau)).prod(2);return np.stack([u,u*0,u*0],1)
    x=angles(src,r)
    if r.method=='connected':return moments(x.reshape(-1,2),r.beta,r.gamma,r.L).reshape(3,-1,5).transpose(1,0,2)
    if r.method=='ideal':return exact(x,r)
    return run(x,r,S,sd)
def train(row):
    g,X,W=ds.data(row);w=W.mean(0);src,z=prep(g,X);ids=src[-1];loss=[]
    for r in configs():
        m=sig(src,z,r,seed(row))
        rules=list(options(r));v=np.empty((len(rules),g.M))
        for a,s in enumerate(rules):v[a,ids]=np.clip(s.base+s.gain*response(s,m),0,1)
        v[:,0]=1.;q=walsh(v*src[1])**2;q/=q.sum(1,keepdims=True)
        loss.extend(4*(1-np.sqrt(q)@w))
    return row['n'],np.array(loss)
def freeze(rows):
    ans={};grid=[s for r in configs() for s in options(r)]
    for n in ds.SIZES:
        losses=np.mean([v for k,v in rows if k==n],axis=0);best={}
        for r,v in zip(grid,losses,strict=True):
            keys=[r.method]
            if r.method in ('coh','ideal','connected','gaps'):
                keys+=['depth'+str(r.L)+'_'+r.method]
            if r.method=='coh' and r.base==0:keys+=['only_coh']
            for k in keys:
                if k not in best or best[k][0]>v:best[k]=(v,r)
        p={k:asdict(r) for k,(v,r) in best.items()}
        for k in ['deph','gaps','ideal','bare','formula','connected']:
            p['same_'+k]=dict(p['coh'],method=k)
        p['same_protected']=dict(p['coh'],method='parity',power=0.,joint=0.)
        p['sampled_parity']=dict(p['parity'],method='coh',beta=p['coh']['beta'],gamma=p['coh']['gamma'],L=p['coh']['L'])
        p['inert']=dict(p['coh'],beta=0.)
        p['deep']=dict(p['coh'],L=12,beta=1.07,gamma=1.18)
        p['shallow']=dict(p['coh'],L=1)
        ans[str(n)]=p
    return ans
def evaluate(arg):
    row,policy=arg;g,X,W=ds.data(row);w=W.mean(0);src,z=prep(g,X)
    res={'pilot':H(src[0],w),'spectral':H(droplet.spectral(g,X),w),'hist':H(g.counts(X)/len(X),w)}
    memo={}
    for k,d in policy.items():
        r=Rule(**d);param=replace(r,base=0,gain=1,power=0,joint=0)
        if param not in memo:memo[param]=sig(src,z,r,seed(row))
        q=decode(src,r,memo[param])
        assert abs(q.sum()-1.)<1e-11 and q.min()>=0.
        res[k]=H(q,w)
    return dict(row,res=res)
def read(name):return json.loads((HERE/('guard_'+name+'.json')).read_text())
def get(n='test',sign=False):return [r for r in read(n) if r['case'].startswith('sign')==sign]
def run_study():
    save='--save' in sys.argv;t=time.time()
    a=[r['seed'] for ph in ['dev','test','repeat'] for r in records(ph)]
    assert len(set(a))==len(a)==588
    with ProcessPoolExecutor(int(os.environ.get('GUARD_WORKERS','11'))) as pool:
        v=list(pool.map(train,records('dev')));policy=freeze(v)
        if save:
            Path('guard_policy.json').write_text(json.dumps(policy,indent=1))
            Path('guard_cal.json').write_text(json.dumps([dict(r,loss=loss.tolist()) for r,(_,loss) in zip(records('dev'),v,strict=True)]))
        else:assert policy==read('policy')
        print('frozen',time.time()-t,flush=True)
        for phase in ['test','repeat']:
            w=list(pool.map(evaluate,[(r,policy[str(r['n'])]) for r in records(phase)]))
            if save:Path('guard_'+phase+'.json').write_text(json.dumps(w))
            else:
                for a,b in zip(w,read(phase),strict=True):
                    assert a['seed']==b['seed'] and max(abs(v-b['res'][k]) for k,v in a['res'].items())<1.e-8
            print(phase,len(w),time.time()-t,flush=True)
def report():
    for n,items in read('policy').items():
        for k in ['coh','ideal','deph','parity','gaps','connected','bare','formula','four']:print(n,k,items[k])
    for name,w in [('test',get()),('repeat',get('repeat')),('both',get()+get('repeat')),('signed',get(sign=True))]:
        print(name,len(w))
        for k in w[0]['res']:print('mean',k,mean(w,k),*[mean([r for r in w if r['n']==n],k) for n in ds.SIZES])
        for key in ['coh','ideal','connected','bare','gaps','depth2_coh']:
            for k in w[0]['res']:
                print('paired',key,k,interval(w,key,k),sum(r['res'][key]<r['res'][k] for r in w))
        for j in sorted(set(r['case'] for r in w)):
            vals=[r for r in w if r['case']==j]
            print('family',j,*[(k,mean(vals,k)) for k in ['coh','deph','ideal','parity','pilot','spectral']])
if __name__=='__main__':
    if '--read' not in sys.argv:run_study()
    report()
