"""Score every mode from a single connected joint draw, repeated a fixed number of times."""
from guard_study import *
from guard_rank import sample as rank_draw
@lru_cache(None)
def native_path():
    t=ct.CDLL(str(HERE/'libguard.so')).path
    i,p,x=ct.c_int,ct.c_void_p,ct.c_double
    t.argtypes=[i,p,x,x,i,i,ct.c_uint64,p,p];t.restype=None
    return t
def chain(x,r,shots=64,sd=700,raw=False,deph=False):
    x=np.ascontiguousarray(x,dtype=float).reshape(-1,2);m=len(x)
    if r.L!=2 or m%2!=1 or not 0<shots<2**24 or m*shots>=2**31 or not np.isfinite(x).all() or abs(x).max()>np.pi/2:raise ValueError('Need two rounds on an odd number of modes, bounded angles and a positive shot count')
    w=np.empty((shots,m),np.uint8) if raw else None;z=np.zeros((3,m))
    native_path()(m,x.ctypes.data,r.beta,r.gamma,shots,int(deph),int(sd),z.ctypes.data,w.ctypes.data if raw else None)
    return (z,w) if raw else z
def read_chain(w):
    w=np.asarray(w,dtype=np.int16)
    if w.ndim!=2 or not len(w) or w.min()<0 or w.max()>3:raise ValueError('Use one column per mode and one row per shot')
    q=1-2*(w&1);p=1-2*(w>>1)
    return np.array([p.mean(0),q.mean(0),(q*p).mean(0)])
def shaped(v):return v.reshape(3,-1,5).transpose(1,0,2)
def full_fit(g,X,r,shots=64,sd=700,kind='coh'):
    src=source(g,X);x=angles(src,r)
    if g.M%5!=1:raise ValueError('Use a multiple of 4 address bits for the connected interface')
    y=moments(x.reshape(-1,2),r.beta,r.gamma,r.L) if kind=='ideal' else chain(x,r,shots,sd,deph=kind=='deph')
    return decode(src,r,shaped(y))
def program(X,bits=3):
    from guard_gate.build import circuit
    g,X,r=setup(X,bits,'depth2_coh')
    if g.M%5!=1:raise ValueError('Use a multiple of 4 address bits')
    return circuit(angles(source(g,X),r).ravel(),r.beta,r.gamma,r.L)
def from_chain(X,words,bits=3):
    g,X,r=setup(X,bits,'depth2_coh')
    if g.M%5!=1 or np.shape(words)[1]!=g.M-1:raise ValueError('Need all nonconstant modes')
    return g,decode(source(g,X),r,shaped(read_chain(words)))
def evaluate_net(row):
    g,X,W=ds.data(row);w=W.mean(0);sd=seed(row);src=source(g,X)
    res={k:row['res'][k] for k in ['coh','depth2_coh','parity','formula','bare','spectral','four','pilot','deph','connected']}
    for key,label,kind in [('net','depth2_coh','coh'),('net_deph','depth2_coh','deph'),('net_ideal','depth2_coh','ideal'),('net_retuned','deph','deph')]:
        r=replace(fitted(row['n'],label),L=2)
        res[key]=H(full_fit(g,X,r,S,sd,kind),w)
    return dict(row,res=res)
def check():
    rng=np.random.default_rng(887654)
    err=tot=0;tv=[]
    for m in (3,5,7,15,31):
        x=np.arctan(rng.normal(size=(m,2)))
        r=Rule('coh',beta=1.07,gamma=1.18,L=2);s=65536
        z,y=chain(x,r,s,9128+m,True);tot+=s
        assert np.allclose(read_chain(y),z,rtol=0,atol=1e-13)
        err=max(err,float(abs(z-moments(x,r.beta,r.gamma,r.L)).max()))
        if m==5:
            _,law=run(x[None],r,0,full=True)
            p=(y>>1)@(1<<np.arange(5));q=(y&1)@(1<<np.arange(5))
            empirical=np.bincount(32*p+q,minlength=1024)/s
            tv.append(float(abs(empirical-law.ravel()).sum()/2))
    assert err<.021 and max(tv)<.055
    return dict(shots=tot,max_error=err,tv=tv)
def show(w):
    for k in w[0]['res']:print(k,mean(w,k),interval(w,'net',k))
if __name__=='__main__':
    print(check(),flush=True)
    if '--read' in sys.argv:rows=read('net')
    else:
        with ProcessPoolExecutor(int(os.environ.get('GUARD_WORKERS','11'))) as pool:
            rows=list(pool.map(evaluate_net,get()+get('repeat')))
        if '--save' in sys.argv:Path('guard_net.json').write_text(json.dumps(rows))
        else:
            for a,b in zip(rows,read('net'),strict=True):assert max(abs(x-b['res'][k]) for k,x in a['res'].items())<1.e-10
    show(rows)
