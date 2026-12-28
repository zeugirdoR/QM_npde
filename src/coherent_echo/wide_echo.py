"""Large-grid benchmark using direct evolution in the pair space, with independent checks."""
import numpy as np,ctypes,sys,json,time
from scipy.fft import fftn,ifftn
from pathlib import Path
import truth,routed,fast_control,protected as e
from roots import Grid
def setup():
    routed.lib=routed.build()
    P=ctypes.c_void_p;I=ctypes.c_int
    k=routed.lib.evolve_protected
    k.argtypes=[I,P,I,P,P,P,P];k.restype=None
def position(g,s,mode='wide',strength=1.):
    D=g.M;shape=(g.B,)*g.d
    v=np.ascontiguousarray(ifftn(s.reshape(shape),norm='ortho').ravel(),complex)
    seq=list(e.schedule(D,mode,strength));T=np.empty((D,D),complex)
    p=np.ascontiguousarray([a for a,b,c in seq],np.int32)
    t=np.array([b for a,b,c in seq],float)
    r=np.ascontiguousarray([c for a,b,c in seq],np.uint8)
    routed.lib.evolve_protected(D,v.ctypes.data,len(seq),p.ctypes.data,t.ctypes.data,r.ctypes.data,T.ctypes.data)
    return np.ascontiguousarray(fftn(T.reshape(shape+shape),norm='ortho',overwrite_x=True).reshape(D,D))
def route(T,s):
    d=routed.routevec(s);u=T@d
    for i in range(0,len(s),96):
        rows=slice(i,i+96)
        T[rows]-=2*u[rows,None]*d[None,:]
    return T
def both(g,s,mode='wide',strength=1.,check=False):
    T=position(g,s,mode,strength)
    out={}
    for name,refl in [('shrink',False),('reflect',True)]:
        if refl:routed.reflect(T,s)
        route(T,s)
        q=routed.decode(g,T)
        if check:
            V=e.pos(g,s,mode,strength,refl)
            assert abs(V-T).max()<1.e-12 and abs(e.fold(g,V)-q).max()<1.e-12
        out[name]=(q,float(1-np.linalg.norm(T[:,0])**2))
        if not refl:route(T,s)
    return out
def test():
    rng=np.random.default_rng(87615)
    for g in [Grid(2,2),Grid(3,2),Grid(2,3),Grid(4,2)]:
        for mode in ['AB','BA','weak','wide','repeat']:
            s=rng.random(g.M);s/=np.linalg.norm(s)
            both(g,s,mode,rng.uniform(-2,2),True)
    print('40 dense comparisons of complex states and output laws passed',flush=True)
def run():
    start=time.time();old=json.load(open('routed.json'));rows=[]
    for law,d,b in truth.CASES:
        g=Grid(d,b);W=truth.continuous_weights(law,g)
        for r in old:
            if r['case']!=law:continue
            n,seed=r['n'],r['seed'];X=truth.data(law,g,n,seed)
            p=routed.pilot(g.counts(X));s=np.sqrt(p);ctrl=fast_control.fit(g,X)
            f=lambda q:routed.metrics(g,W,q,seed+233333)
            res={'selector':f(ctrl),'pilot':f(p),'raw_wide':r['res']['root_routed']}
            assert np.max(abs(np.array(res['selector'])-r['res']['select']))<1.e-11
            assert np.max(abs(np.array(res['pilot'])-r['res']['pilot']))<1.e-11
            mass={}
            for name,(q,u) in both(g,s).items():
                res[name]=f(q);mass[name]=u
            rows.append(dict(case=law,n=n,seed=seed,res=res,mass=mass))
        print(law,len(rows),round(time.time()-start,3),flush=True)
    return rows
def summary(rows):
    for case in ['ALL']+[x[0] for x in truth.CASES]:
        sub=[r for r in rows if case=='ALL' or r['case']==case]
        print(case,len(sub),'exact, 16D, 128D Hellinger')
        for k in sub[0]['res']:print(k,np.mean([r['res'][k] for r in sub],0).round(7))
        print('mean residual probability without, with terminal reflections',np.mean([list(r['mass'].values()) for r in sub],0))
if __name__=='__main__':
    path=Path('wide_echo.json')
    if '--read' in sys.argv:summary(json.loads(path.read_text()));sys.exit()
    setup();test()
    if '--test' in sys.argv:sys.exit()
    rows=run();summary(rows)
    if '--save' in sys.argv:path.write_text(json.dumps(rows,separators=(',',':')))
    else:
        saved=json.loads(path.read_text());assert len(rows)==len(saved)
        for x,y in zip(rows,saved):
            assert x['seed']==y['seed']
            for k in x['res']:assert np.allclose(x['res'][k],y['res'][k],rtol=0,atol=1.e-10)
