"""Actual fitted states, matched uniform inputs, and independent nested-shot diagnostics."""
from tri_study import *
from tri import product as closure
import tri_rank as tr
from collections import defaultdict
def rms(x):return float(np.sqrt(np.mean(abs(x)**2)))
def diagnose(row):
    n=row['n'];g,X,W=ds.data(row);w=W.mean(0);src=source(g,X)
    null=source(g,np.random.default_rng(row['seed']+382000174).random(X.shape))
    r=fitted(n);f,p,k=inputs(src,r)
    def initial(v):
        a,b,j=inputs(v,r)
        one=replace(r,R=1);const=b*0
        return dict(first=rms(run(a,b,one,0)-run(a,const,one,0)),final=rms(run(a,b,r,0)-run(a,const,r,0)),
                    rms_f=rms(a),rms_t=rms(b/r.lam),pilot=float(np.sum(v[1][v[3][j]]**2)))
    a=initial(src);u=initial(null)
    h=features(src,r.tau)['f']
    def dist(y):
        z=h.copy();z[k]=y;return decode(src,r,z)
    vv=tr.kron_many(tr.local(f,p));U=tr.unitary(r.g,r.d)
    history=[]
    for R in range(1,5):
        rr=replace(r,R=R);vv=tr.advance(vv,U,15);law=abs(vv)**2;z=tr.signs(law)
        native_z=run(f,p,rr,0)
        assert np.max(abs(native_z-z))<1.e-10 and abs(z.sum()-f.sum())<1.e-10
        prod=closure(f,p,rr);pind=tr.kron_many(np.stack([1.+prod,1.-prod],1)*.5)
        q=dist(z);q0=dist(prod);h0=H(q,w);h1=H(q0,w)
        h2=float(np.linalg.norm(np.sqrt(q)-np.sqrt(q0))/np.sqrt(2))
        assert abs(h0-h1)<=h2+1.e-10 and (R!=1 or rms(z-prod)<1.e-11)
        history.append(dict(**tr.compression(vv,15),exactH=h0,prodH=h1,between=h2,z_error=rms(z-prod),
                            shot64=float(np.sqrt(np.mean(1.-z*z)/64)),tv=float(np.sum(abs(pind-law))/2)))
    shots={}
    for key in ['coh','deph','same_deph','one']:
        t=fitted(n,key);f1,p1,j=inputs(src,t);v=features(src,t.tau)['f'];loss={}
        _,words=run(f1,p1,t,1024,seed(row)+731122,True)
        for q in [8,64,256,1024,0]:
            v[j]=read_words(words[:q]) if q else run(f1,p1,t,0)
            loss[str(q)]=H(decode(src,t,v),w)
        shots[key]=loss
    return dict(seed=row['seed'],case=row['case'],n=n,R=r.R,real=a,null=u,history=history,shots=shots,
                mix=row['res']['mix'],local=row['res']['local'])
def compute():
    count=defaultdict(int);small=[]
    for v in get()+get('repeat'):
        h=v['part'],v['n'],v['case'];count[h]+=1
        if count[h]<=4:small.append(v)
    assert len(small)==120
    with ProcessPoolExecutor(int(os.environ.get('TRI_WORKERS','12'))) as pool:return list(pool.map(diagnose,small))
def report_scan(rows):
    for n in [None,*ds.SIZES]:
        v=[r for r in rows if not n or n==r['n']]
        for k in ['real','null']:print(n,k,{j:np.mean([r[k][j] for r in v]) for j in v[0][k]})
        for R in range(1,5):
            part=[r['history'][R-1] for r in v]
            print(n,R,{j:float((np.median if j in ('rank999','entropy','tail16','tv') else np.mean)([u[j] for u in part])) for j in part[0]})
    for k in rows[0]['shots']:print(k,{j:np.mean([u['shots'][k][j] for u in rows]) for j in rows[0]['shots'][k]})
    print('mix',np.mean([u['mix'] for u in rows]),'local',np.mean([u['local'] for u in rows]))
    w=get()+get('repeat')
    for pre in ['','all_']:
        for k in ['same_ideal','same_product','same_reverse','same_zero','deph','mix','one']:
            a=np.array([v['res'][pre+'coh']-v['res'][pre+k] for v in w])
            print(pre+'coh',k,interval(w,pre+'coh',pre+k),np.sum(a< -1e-12),np.sum(abs(a)<=1.e-12),np.sum(a>1.e-12))
        print('exact minus closure',interval(w,pre+'same_ideal',pre+'same_product'))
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
        if '--save' in sys.argv:Path('tri_scan.json').write_text(json.dumps(db))
        else:compare(db,read('scan'))
    report_scan(db)
