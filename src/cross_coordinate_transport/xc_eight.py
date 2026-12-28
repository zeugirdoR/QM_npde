"""Exact deep CZ at m=8 on four-variable, four-bin observations. No D² by D² matrix."""
import xc
from xc_test import *
import xc_local
def large_apply(g,s,idx,V,inverse=False):
    n=len(idx);assert V.flags.c_contiguous and V.shape==(n,n) and V.dtype==float
    core=ct.CDLL(str(Path(__file__).resolve().with_name('libbig.so')))
    func=core.process;func.argtypes=lib().process.argtypes;func.restype=None
    func(g.m,g.bits,s.L(g),s.a,s.k,s.u,n,ptr(idx),ptr(V),int(inverse),0)
def net(g,s,mid=False):
    assert s.mode=='cz' or mid
    T=np.zeros((g.M*g.M,g.M))
    for idx,ph,E in sectors(g):
        V=np.eye(len(idx));large_apply(g,s,idx,V)
        if mid:
            np.square(V,out=V)
            # group the input column according to A; no extra n-by-n transpose
            order=ph%g.M
            agg=np.zeros((len(idx),g.M))
            for j in range(0,len(idx),128):
                block=np.ascontiguousarray(V[j:j+128].T)
                lo=len(block.T)
                buf=np.zeros((lo,g.M))
                for i in range(g.M):
                    cols=order==i
                    if cols.any():buf[:,i]=block[cols].sum(0)
                agg[j:j+lo]=buf
            T[ph]=V.T@agg
        else:
            V[1==(E&1)]*=-1.
            large_apply(g,s,idx,V,True);np.square(V,out=V)
            T[ph]=collapse(g,ph,V)
        del V
    assert max(abs(T.sum(1)-1))<1e-9
    return T
def stochastic(g,s,P):
    p=(P[:,:,None]*P[:,None,:]).reshape(len(P),-1).T.copy()
    z=np.arange(g.M**2);chain=[t+r*g.m for t in xc_local.chain(g.d,g.bits) for r in range(2)]
    gates=[]
    for ell in range(s.L(g)):
        for i in range(ell%2,2*g.m-1,2):
            x,y=chain[i:i+2];u=2**(-s.u*((i//2)//g.d));a=s.a*u*(1+.35*np.sin(ell*(i+1)))*(s.k if i%2 else 1.)
            f=np.sin(a)**2 if s.mode=='deph' else (s.k if i%2 else s.a)*u
            gates.append((x,y,f))
    for x,y,f in gates+gates[::-1]:
        r=z[(((z>>x)&1)==0)&(((z>>y)&1)==1)];j=r^(1<<x)^(1<<y)
        diff=f*(p[j]-p[r]);p[r]+=diff;p[j]-=diff
    return p.T.reshape(len(P),g.M,g.M).sum(1)
def crossover(g,s,P):
    z=np.arange(g.M);out=np.zeros_like(P)
    for mask in range(g.M):
        h=mask^(g.M-1)
        w=np.prod([s.a*2**(-s.u*(i%g.bits)) if (mask>>i)&1 else 1.-s.a*2**(-s.u*(i%g.bits)) for i in range(g.m)])
        a=np.array([np.bincount(z&mask,weights=p,minlength=g.M)[z&mask] for p in P])
        b=np.array([np.bincount(z&h,weights=p,minlength=g.M)[z&h] for p in P])
        out+=w*a*b
    return out
def check():
    g=Grid(2,2);p=np.random.default_rng(91743).dirichlet(np.ones(16),size=5)
    for k in ['net','mid','walk','deph','cross']:
        s,l=config(256,k)
        q=exact(p,bank(g,s)[s.mode])
        z=exact(p,net(g,s,k=='mid')) if k in ['net','mid'] else crossover(g,s,p) if k=='cross' else stochastic(g,s,p)
        assert abs(q-z).max()<1.e-12
def run():
    check();start=time.time()
    g=Grid(4,2);rs=[dict(r,b=2) for t0 in ['main','repeat'] for r in ds.jobs(t0) if r['d']==4 and r['n']==256 and not r['case'].startswith('sign')]
    rows,P,W,_=fits(g,rs);f=W.mean(1)
    for k in ['net','mid','cross','walk','local','deph','matched_local']:
        s,l=params(256)[k]
        if k in ['net','mid']:q=exact(P,net(g,s,k=='mid'))
        elif k=='cross':q=crossover(g,s,P)
        elif k in ['walk','deph']:q=stochastic(g,s,P)
        else:q=local_exact(P,g,s)
        assert np.max(abs(q.sum(1)-1.))<1e-9
        for r,h in zip(rows,score(blend(P,q,l),f)):r['res'][k]=float(h)
        print('elapsed',k,round(time.time()-start,3),flush=True)
    return rows
def show(w):
    for k in w[0]['res']:print(k,len(w),avg(w,k),interval(w,'net',k))
if __name__=='__main__':
    f=Path('xc_eight.json')
    if '--read' in sys.argv:check();show(json.loads(f.read_text()));sys.exit()
    w=run();show(w)
    if '--save' in sys.argv:f.write_text(json.dumps(w))
    else:
        for x,y in zip(w,json.loads(f.read_text()),strict=True):assert max(abs(x['res'][k]-v) for k,v in y['res'].items())<1e-8
