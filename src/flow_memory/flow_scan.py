"""Fixed-budget sensitivity, matched controls, mode transport and shot counts."""
from flow_study import *
NAMES=['coh','tree','tree_deph','deph','gap','bare','local','agreement','ideal','mix','butterfly','butterfly_mix']
BASES=np.arange(10,101)/100
SHOTS=[8,64,512]
def rms(x):return float(np.sqrt(np.mean(x*x)))
def train_fine(row):
    g,X,W=ds.data(row);w=W.mean(0);s=source(g,X);loss={}
    for k in NAMES:
        r=fitted(len(X),k);z=score(angles(s,r),r,S,seed(row));a=np.ones((len(BASES),g.M))
        a[:,s[-1]]=cap(z,BASES,np.full(len(BASES),r.gain))
        q=walsh(a*s[1])**2;q/=q.sum(1,keepdims=True)
        loss[k]=4*(1.-np.sqrt(q)@w)
    return len(X),loss
def choose(rows):
    return {str(n):{k:float(BASES[np.argmin(np.mean([u[k] for j,u in rows if j==n],axis=0))]) for k in NAMES} for n in ds.SIZES}
def evaluate_fine(args):
    row,cal=args;g,X,W=ds.data(row);w=W.mean(0);s=source(g,X);loss={}
    def h(r):return H(decode(s,r,score(angles(s,r),r,S,seed(row))),w)
    for k in NAMES:
        r=fitted(len(X),k)
        loss[k]=h(replace(r,base=cal[k]))
    for key in ['tree','clip_coh','raw_coh','butterfly','ideal']:
        r=fitted(len(X),key)
        loss['orig_'+key]=row['res'][key]
        loss['matched_'+key]=h(replace(r,kind='deph' if r.kind=='coh' else 'mix'))
    return dict(seed=row['seed'],n=row['n'],case=row['case'],res=loss)
def scan(row):
    g,X,W=ds.data(row);w=W.mean(0);s=source(g,X);r=fitted(len(X),'coh');x=angles(s,r)
    u=angles(source(g,np.random.default_rng(row['seed']+1928379327).random(X.shape)),r)
    def path(y):
        a=exact(y,r,history=True);b=exact(y,r,'deph',True)
        return dict(change=np.sqrt(np.mean((a-a[0])**2,1)).tolist(),interference=np.sqrt(np.mean((a-b)**2,1)).tolist(),
                    drift=float(abs(a.mean(1)-a[0].mean()).max()))
    paths={'data':path(x),'uniform':path(u)}
    z=exact(x,r);m=exact(x,r,'deph');z0=np.sin(x).prod(1)
    wt=walsh(w)[s[-1]]**2;wt/=wt.sum()
    live=score(x,r,S,seed(row));q=decode(s,r,live)
    assert abs(H(q,w)-row['res']['coh'])<1.e-9
    a,b=weights(z,r),weights(m,r)
    diagnostics=dict(phase=rms(z-m),shot=rms(live-z),Merror=(live-z).mean(),signal=float(wt@(z-m)),gain_signal=float(wt@(a-b)),
                     zeromean=float((z-z0).mean()),budget=float(abs(a.mean()-b.mean())),tau=r.tau,
                     relative=float(np.mean(abs(a-b))),base=r.base,active=float(np.mean((a>0)&(a<1))))
    tests={}
    for k in ['coh','deph','bare']:
        t=fitted(len(X),k);y=angles(s,t);N=max(SHOTS)
        _,wds=run(y,t,N,seed(row)+151117,True);v=wds.reshape(2,N//2,-1)
        tests[k]={str(h):H(decode(s,t,read_words(v[:,:h//2].reshape(h,-1))),w) for h in SHOTS}
        tests[k]['exact']=H(decode(s,t,score(y,t,0,0)),w)
    return dict(seed=row['seed'],n=row['n'],case=row['case'],paths=paths,diag=diagnostics,shots=tests,local=row['res']['local'])
def compute():
    seen=defaultdict(int);small=[];rows=get()+get('repeat')
    for r in rows:
        k=r['case'],r['n'],r['part'];seen[k]+=1
        if seen[k]<=4:small.append(r)
    assert len(small)==120
    with ProcessPoolExecutor(int(os.environ.get('FLOW_WORKERS','11'))) as pool:
        cal=choose(list(pool.map(train_fine,records('dev'))))
        results=list(pool.map(evaluate_fine,[(r,cal[str(r['n'])]) for r in rows]))
        scans=list(pool.map(scan,small))
    return dict(cal=cal,results=results,scans=scans)
def report_scan(db):
    w=db['results'];print(db['cal'])
    for k in w[0]['res']:print(k,mean(w,k),interval(w,'coh',k))
    for k in ['tree','clip_coh','raw_coh','butterfly','ideal']:print('match',k,interval(w,'orig_'+k,'matched_'+k))
    v=db['scans']
    for n in [None,*ds.SIZES]:
        subset=[r for r in v if not n or r['n']==n];h=[r['diag'] for r in subset]
        print(n,{k:float(np.mean([r[k] for r in h])) for k in h[0]},'charge RMS',rms(np.array([r['Merror'] for r in h])))
        for k in ['data','uniform']:print(k,np.mean([r['paths'][k]['interference'] for r in subset],axis=0)[[1,2,4,8,12]])
    for k in v[0]['shots']:print(k,{j:np.mean([r['shots'][k][j] for r in v]) for j in v[0]['shots'][k]})
    print('local',np.mean([r['local'] for r in v]))
    print('max drift',max(r['paths'][k]['drift'] for r in v for k in ['data','uniform']))
def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:compare(x[k],y[k])
    elif isinstance(x,list):
        for a,b in zip(x,y,strict=True):compare(a,b)
    elif isinstance(x,float):assert abs(x-y)<1.e-8
    else:assert x==y
if __name__=='__main__':
    if '--read' in sys.argv:db=read('scan')
    else:
        db=compute()
        if '--save' in sys.argv:Path('flow_scan.json').write_text(json.dumps(db))
        else:compare(db,read('scan'))
    report_scan(db)
