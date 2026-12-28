"""Response, finite shot and offset checks. Additional controls use the frozen study splits."""
from weak_study import *
ES=[0.,.005,.01,.02,.04,.08]
SHOTS=[8,64,512]
names=['deph','coh','conserved','agreement','gap','bare']
bases=np.arange(101)/100
def rms(u):return float(np.sqrt(np.mean(u**2)))
def null(n):
    grid=Grid(4,3);r=fitted(n);zs=[]
    for j in range(20):
        X=np.random.default_rng(11800000+n*100+j).random((n,4))
        x=angles(source(grid,X),r)
        zs.append(exact(x,r).mean()-np.sin(x).prod(1).mean())
    return float(np.mean(zs))
def refine(row):
    g,X,W=ds.data(row);w=W.mean(0);src=source(g,X);ans={}
    for k in names:
        r=fitted(len(X),k);z=score(angles(src,r),r,S,seed(row));v=np.ones((len(bases),g.M))
        v[:,src[-1]]=np.clip(bases[:,None]+r.gain*(z-r.center*z.mean()),0.,1.)
        q=walsh(v*src[1])**2;q/=q.sum(1,keepdims=True);ans[k]=4*(1.-np.sqrt(q)@w)
    return len(X),ans
def chosen(rows):
    return {str(n):{k:float(bases[np.argmin(np.mean([a[k] for h,a in rows if h==n],axis=0))]) for k in names} for n in ds.SIZES}
def offset(arg):
    row,cal,adj=arg;g,X,W=ds.data(row);w=W.mean(0);src=source(g,X);ans={}
    for k in names:
        r=fitted(len(X),k);z=score(angles(src,r),r,S,seed(row))
        assert abs(H(decode(src,r,z),w)-row['res'][k])<1e-9
        ans[k]=row['res'][k]
        ans[k+'_fine']=H(decode(src,replace(r,base=cal[k]),z),w)
        if k=='conserved':
            assert replace(fitted(len(X),'coh'),e=0.)==r
            ans['fixed_offset']=H(decode(src,r,z+adj),w)
    return dict(seed=row['seed'],case=row['case'],n=row['n'],res=ans)
def sweep(row):
    g,X,W=ds.data(row);w=W.mean(0);src=source(g,X)
    r=fitted(len(X));x=angles(src,r);z0=exact(x,replace(r,e=0));zi=exact(x,r);zl=exact(x,r,True)
    z=run(x,r,S,seed(row));delta=zi-z0
    assert abs(z0.mean()-np.sin(x).prod(1).mean())<1.e-11
    def loss(z):return H(decode(src,r,z),w)
    assert abs(loss(z)-row['res']['coh'])<1.e-9
    s=dict(drift=delta.mean(),frac=delta.mean()**2/np.mean(delta**2),
           residual=delta.std(),change=rms(delta),error=rms(zi-zl),noise=rms(z-zi),Mnoise=(z-zi).mean(),
           ideal=loss(zi),linear=loss(zl),ideal0=loss(z0),shift=loss(z0+delta.mean()),centered=loss(zi-delta.mean()))
    U=np.random.default_rng(row['seed']+427099611).random(X.shape)
    u=angles(source(g,U),r);s['null']=(exact(u,r)-np.sin(u).prod(1)).mean()
    # Standardized, positive e, tau=1 and g=.55 for all n.
    r0=Rule();x0=angles(src,r0);u0=u
    if r.tau!=1:u0=np.arctan(np.tan(u)*r.tau)
    curves={}
    for label,y in [('data',x0),('uniform',u0),('zero',np.zeros_like(x0))]:
        q=np.sin(y).prod(1).mean();slope=exact(y,replace(r0,e=1.),True).mean()-q
        curves[label]=[dict(e=e,drift=exact(y,replace(r0,e=e)).mean()-q,predicted=e*slope,
            deph=exact(y,replace(r0,e=e),control='deph').mean()-q) for e in ES]
    shots={}
    for k in ['coh','conserved','deph','bare']:
        a=fitted(len(X),k);y=angles(src,a);N=max(SHOTS)
        _,words=run(y,a,N,seed(row)+410007,True);b=words.reshape(2,N//2,-1)
        shots[k]={str(h):H(decode(src,a,read_words(b[:,:h//2,:].reshape(h,-1))),w) for h in SHOTS}
        shots[k]['exact']=H(decode(src,a,score(y,a,0,0)),w)
    return dict(seed=row['seed'],case=row['case'],n=len(X),curves=curves,diag=s,shots=shots)
def compute():
    seen=defaultdict(int);small=[];rows=get()+get('repeat')
    for row in rows:
        k=row['case'],row['n'],row['part'];seen[k]+=1
        if seen[k]<=4:small.append(row)
    assert len(small)==120
    with ProcessPoolExecutor(int(os.environ.get('WEAK_WORKERS','11'))) as pool:
        cal=chosen(list(pool.map(refine,records('dev'))))
        offs=dict(zip(map(str,ds.SIZES),pool.map(null,ds.SIZES)))
        results=list(pool.map(offset,[(r,cal[str(r['n'])],offs[str(r['n'])]) for r in rows]))
        scans=list(pool.map(sweep,small))
    return dict(cal=cal,offs=offs,results=results,scans=scans)
def report_scan(db):
    w=db['results'];print(db['cal'],db['offs'])
    for k in w[0]['res']:print(k,mean(w,k),interval(w,'coh',k),interval(w,'coh_fine',k))
    v=db['scans']
    for n in [None,*ds.SIZES]:
        h=[r['diag'] for r in v if not n or r['n']==n]
        print(n,{k:float(np.mean([r[k] for r in h])) for k in h[0]},'charge RMS',rms(np.array([r['Mnoise'] for r in h])))
    for k in v[0]['shots']:print(k,{j:np.mean([r['shots'][k][j] for r in v]) for j in v[0]['shots'][k]})
    for k in v[0]['curves']:
        print(k,np.mean([[[*p.values()] for p in r['curves'][k]] for r in v],axis=0))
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
        if '--save' in sys.argv:Path('weak_scan.json').write_text(json.dumps(db))
        else:compare(db,read('scan'))
    report_scan(db)
