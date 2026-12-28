"""Measure accuracy of circuit emulation for conditional, pooled and bypass-mixed A laws."""
from xc_rank import *
from concurrent.futures import ProcessPoolExecutor
for base in [ROOT,ROOT.parent/'xc']:
    if (base/'truth.py').exists():
        sys.path.insert(0,str(base))
        break
import truth
from roots import Grid

def typical(name,m,b,xseed,nrows):
    g=Grid(m//b,b)
    if name=='uniform':labels=np.random.default_rng(xseed).integers(g.M,size=2*nrows)
    else:labels=g.labels(truth.data(name,g,2*nrows,xseed))
    return labels.reshape(nrows,2)
def experiment(config):
    name,m,b,xseed,nrows,a,kappa,u,L,phi,lam=config
    ids=typical(name,m,b,xseed,nrows);t=schedule(m,b,a,kappa,u,L)
    caps=(8,16,32)
    pooled={'exact':[], 'deph':[],'input':[]}
    for cap in caps:pooled['chi'+str(cap)]=[]
    stats=[]
    for x,y in ids:
        z=label(x,y,m,b);v=dense(z,t,phi)
        p=marginal(v,m,b);pop=marginal(dense(z,t,phi,True),m,b,True)
        P=np.eye(1,1<<m,int(x)).ravel()
        mask=((np.arange(1<<m)^x)&~(x^y))!=0
        stats.append([spectrum(v)['rank999'],float(p[mask].sum())])
        pooled['exact'].append(p);pooled['deph'].append(pop);pooled['input'].append(P)
        for cap in caps:
            state=MPS(2*m,z,cap).evolve(t,phi)
            pooled['chi'+str(cap)].append(marginal(state.dense(),m,b))
    Q={k:np.mean(v,axis=0) for k,v in pooled.items()}
    mix=lambda p:lam*p+(1.-lam)*Q['input']
    result={}
    for k,v in pooled.items():
        if k=='exact':continue
        error=[dist(p,q) for p,q in zip(pooled['exact'],v)]
        result[k]=dict(mean=float(np.mean(error)),median=float(np.median(error)),maximum=max(error),
               pooled=dist(Q['exact'],Q[k]),mixed=dist(mix(Q['exact']),mix(Q[k])))
    return dict(setup=config,ranks=[float(i) for i in np.median(stats,axis=0)],maximum=max(x[0] for x in stats),result=result)
def display(r):
    name,m,b,seed,n,a,k,u,L,phi,w=r['setup']
    print('%s m%d b%d n%d a%.3g k%.3g u%.2g L%d phi%.4g w%.4g medrank%.1f maxrank%d leak%.3g'%(name,m,b,n,a,k,u,L,phi,w,r['ranks'][0],r['maximum'],r['ranks'][1]),
      *['%s=%.6g/%.6g/%.6g'%(key,d['mean'],d['pooled'],d['mixed']) for key,d in r['result'].items()],flush=True)
def suite():
    for j,(name,m,b) in enumerate([('joint',6,1),('chain',8,2),('uniform',8,1)]):
        for phi in [np.pi,np.pi/2]:
            for L in [2,2*m]:
                yield (name,m,b,9814252071+j,32,.8,1.,0.,L,phi,1.)
def execute(path,configs):
    if '--read' in sys.argv:
        for row in json.loads(path.read_text()):display(row)
        return
    rows=[]
    with ProcessPoolExecutor(3) as pool:
        for row in pool.map(experiment,configs):rows.append(row);display(row)
    if '--save' in sys.argv:path.write_text(json.dumps(rows,indent=1))
    else:
        for r,s in zip(rows,json.loads(path.read_text()),strict=True):
            for k in r['result']:
                for what in ['mean','maximum','mixed','pooled']:
                    assert abs(r['result'][k][what]-s['result'][k][what])<2.e-6
if __name__=='__main__':execute(Path(__file__).with_suffix('.json'),suite())
