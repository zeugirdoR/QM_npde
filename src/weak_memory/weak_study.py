from weak import *
import xc_data as ds, droplet,sys,os,time
from study import interval
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
S=64
TAU=[.5,1.,2.5]; G=[.2,.55]; E=[-.04,-.01,.01,.04]
BASE=[0.,.5,.8,1.]; GAIN=[.125,.5,2.,8.]; CENTER=[-1.,0.,1.]
def records(phase):
    offset={'dev':51223096717315,'test':55809948751025,'repeat':59363104328160}[phase]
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
        for k in ['bare','agreement']:yield k,Rule(k,t)
        for b in [-.5,.5,1.]:yield 'local',Rule('local',t,power=b)
        for g in G:
            for k in ['coh','ideal','deph']:yield {'coh':'conserved','ideal':'ideal0','deph':'deph0'}[k],Rule(k,t,g,.74,0.)
            for e in E:
                for k in ['coh','ideal','linear','gap','deph']:yield k,Rule(k,t,g,.74,e)
def options(r):
    for h,k,c in product(BASE,GAIN,CENTER):yield replace(r,base=h,gain=k,center=c)
def train(row):
    g,X,W=ds.data(row);w=W.mean(0);src=source(g,X);ids=src[-1];loss=[]
    base,gain,center=np.array(list(product(BASE,GAIN,CENTER))).T[:,:,None]
    v=np.empty((len(base),g.M));v[:,0]=1.
    for key,r in configs():
        z=score(angles(src,r),r,S,seed(row))
        v[:,ids]=np.clip(base+gain*(z-center*z.mean()),0.,1.)
        q=walsh(v*src[1])**2;q/=q.sum(1,keepdims=True)
        loss.extend(4*(1-np.sqrt(q)@w))
    return row['n'],np.array(loss)
def freeze(rows):
    ans={};grid=[(k,s) for k,r in configs() for s in options(r)]
    for n in ds.SIZES:
        losses=np.mean([v for k,v in rows if k==n],axis=0);best={}
        for (key,r),v in zip(grid,losses,strict=True):
            keys=[key]
            if key=='coh':keys+=['center_'+str(int(r.center))]
            for k in keys:
                if k not in best or best[k][0]>v:best[k]=(v,r)
        p={k:asdict(r) for k,(v,r) in best.items()}
        for k in ['deph','gap','ideal','bare','linear','agreement']:p['same_'+k]=dict(p['coh'],kind=k)
        for k,w in [('zero',dict(e=0.)),('nozz',dict(d=0.)),('noswap',dict(g=0.)),('reverse',dict(e=-p['coh']['e'])),('uncenter',dict(center=0.)),('center',dict(center=1.))]:
            p['same_'+k]=dict(p['coh'],**w)
        ans[str(n)]=p
    return ans
def evaluate(arg):
    row,policy=arg;g,X,W=ds.data(row);w=W.mean(0);src=source(g,X)
    res={'pilot':H(src[0],w),'spectral':H(droplet.spectral(g,X),w),'hist':H(g.counts(X)/len(X),w)}
    memo={}
    for k,d in policy.items():
        r=Rule(**d);param=replace(r,base=0,gain=1,center=0)
        if param not in memo:memo[param]=score(angles(src,r),r,S,seed(row))
        q=decode(src,r,memo[param])
        assert abs(q.sum()-1.)<1e-11 and q.min()>=0.
        res[k]=H(q,w)
    return dict(row,res=res)
def read(name):return json.loads((HERE/('weak_'+name+'.json')).read_text())
def get(n='test',sign=False):return [r for r in read(n) if r['case'].startswith('sign')==sign]
def run_study():
    save='--save' in sys.argv;t=time.time()
    a=[r['seed'] for ph in ['dev','test','repeat'] for r in records(ph)]
    assert len(set(a))==len(a)==588
    with ProcessPoolExecutor(int(os.environ.get('WEAK_WORKERS','11'))) as pool:
        v=list(pool.map(train,records('dev')));policy=freeze(v)
        if save:
            Path('weak_policy.json').write_text(json.dumps(policy,indent=1))
            Path('weak_cal.json').write_text(json.dumps([dict(r,loss=loss.tolist()) for r,(_,loss) in zip(records('dev'),v,strict=True)]))
        else:assert policy==read('policy')
        print('frozen',time.time()-t,flush=True)
        for phase in ['test','repeat']:
            w=list(pool.map(evaluate,[(r,policy[str(r['n'])]) for r in records(phase)]))
            if save:Path('weak_'+phase+'.json').write_text(json.dumps(w))
            else:
                for a,b in zip(w,read(phase),strict=True):
                    assert a['seed']==b['seed'] and max(abs(v-b['res'][k]) for k,v in a['res'].items())<1.e-8
            print(phase,len(w),time.time()-t,flush=True)
def report():
    for n,items in read('policy').items():
        for k in ['coh','ideal','deph','agreement','gap','linear','bare','local','conserved']:print(n,k,items[k])
    for name,w in [('test',get()),('repeat',get('repeat')),('both',get()+get('repeat')),('signed',get(sign=True))]:
        print(name,len(w))
        for k in w[0]['res']:print('mean',k,mean(w,k),*[mean([r for r in w if r['n']==n],k) for n in ds.SIZES])
        for key in ['coh','ideal','linear','bare','gap','conserved']:
            for k in w[0]['res']:
                print('paired',key,k,interval(w,key,k),sum(r['res'][key]<r['res'][k] for r in w))
        for j in sorted(set(r['case'] for r in w)):
            vals=[r for r in w if r['case']==j]
            print('family',j,*[(k,mean(vals,k)) for k in ['coh','deph','ideal','agreement','pilot','spectral']])
if __name__=='__main__':
    if '--read' not in sys.argv:run_study()
    report()
