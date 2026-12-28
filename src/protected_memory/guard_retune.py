"""Follow-up. Calibrate using the true full-width finite-shot sampler on development data only."""
from guard_connected import *
def menu():
    for t in TAU:
        yield Rule('deph',t,L=2)
        for b,c in PHASES:yield Rule('coh',t,b,c,2)
def calibrate(row):
    g,X,W=ds.data(row);w=W.mean(0);src=source(g,X);ids=src[-1];loss=[]
    for r in menu():
        z=shaped(chain(angles(src,r),r,S,seed(row),deph=r.method=='deph'))
        rules=list(options(r));v=np.empty((len(rules),g.M))
        for a,s in enumerate(rules):v[a,ids]=np.clip(s.base+s.gain*response(s,z),0,1)
        v[:,0]=1.;q=walsh(v*src[1])**2;q/=q.sum(1,keepdims=True)
        loss.extend(4*(1-np.sqrt(q)@w))
    return row['n'],np.array(loss)
def lock(cal):
    grid=[s for r in menu() for s in options(r)];p={}
    for n in ds.SIZES:
        risk=np.mean([v for k,v in cal if k==n],axis=0)
        p[str(n)]={k:asdict(min((v for v in zip(risk,grid) if v[1].method==k),key=lambda v:v[0])[1]) for k in ['coh','deph']}
    return p
def measure(arg):
    row,c=arg;g,X,W=ds.data(row);w=W.mean(0);sd=seed(row)
    a=Rule(**c['coh']);b=Rule(**c['deph']);res=row['res'].copy()
    for key,r,kind in [('fresh',a,'coh'),('fresh_deph',b,'deph'),('fresh_same',a,'deph'),('fresh_ideal',a,'ideal')]:
        res[key]=H(full_fit(g,X,r,S,sd,kind),w)
    return dict(row,res=res)
def study():
    with ProcessPoolExecutor(int(os.environ.get('GUARD_WORKERS','10'))) as pool:
        p=lock(list(pool.map(calibrate,records('dev'))))
        rows=list(pool.map(measure,[(r,p[str(r['n'])]) for r in read('net')]))
    return dict(policy=p,rows=rows)
if __name__=='__main__':
    if '--read' in sys.argv:db=read('retune')
    else:
        db=study()
        if '--save' in sys.argv:Path('guard_retune.json').write_text(json.dumps(db))
        else:
            ref=read('retune');assert ref['policy']==db['policy']
            for a,b in zip(db['rows'],ref['rows'],strict=True):
                assert a['seed']==b['seed'] and max(abs(v-b['res'][k]) for k,v in a['res'].items())<1e-9
    print(db['policy']);w=db['rows']
    for k in ['fresh','fresh_deph','fresh_same','fresh_ideal','formula','parity','net','spectral','bare']:
        print(k,mean(w,k),interval(w,'fresh',k))
