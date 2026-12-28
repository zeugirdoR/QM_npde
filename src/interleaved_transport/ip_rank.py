"""Interleaved phases. Full states, matrix product approximations and pooling."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS']:os.environ[name]='1'
from pathlib import Path
from functools import lru_cache
import math,json,sys,ctypes
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT=Path(__file__).resolve().parent
def schedule(m,b,a,u,K):
    d=m//b
    assert d*b==m and K>0
    r=np.arange(K)[:,None,None];l=np.arange(2)[None,:,None];i=np.arange(2*m-1)
    sign=np.where((r%2==1)&(i%2==0),-1.,1.)
    return sign*a*2.**(-u*((i//2)//d))*(1+.35*np.sin((2*r+l)*(i+1)))*((l+i)%2==0)
def order(m,b):
    d=m//b
    return [(k%d)*b+k//d for k in range(m)]
def label(x,xp,m,b):
    return sum((int((x>>j)&1)+2*int((xp>>j)&1))<<(2*k) for k,j in enumerate(order(m,b)))
@lru_cache(maxsize=10)
def index(m,b):
    d=np.arange(1<<(2*m),dtype=np.int32);q=np.zeros_like(d)
    for k,j in enumerate(order(m,b)):q|=((d>>(2*k))&1)<<j
    return q
@lru_cache(maxsize=5)
def phase(n,phi):
    p=np.arange(1<<n,dtype=np.int32)
    t=np.zeros(1<<n,dtype=np.int32)
    for j in range(n-1):t+=((p>>j)&3)==3
    if phi==math.pi:return 1.-2.*(t&1)
    return np.exp(1j*phi*t)
@lru_cache(None)
def accelerator():
    path=ROOT/'xc_dense.so'
    if not path.exists():return None
    f=ctypes.CDLL(str(path)).step;I=ctypes.c_int;P=ctypes.c_void_p
    f.argtypes=[I,I,P,P,P,I];f.restype=None
    return f
def dense(z,t,phi,pop=False,fast=True):
    K,L,w=t.shape;n=w+1
    assert n<=24 and 0<=z<1<<n and t.dtype==np.float64 and t.flags.c_contiguous
    h=phase(n,phi)
    v=np.zeros(1<<n,dtype=float if pop else h.dtype);v[z]=1.
    if fast and accelerator() is not None:
        for stage in t:accelerator()(n,L,stage.ctypes.data,h.ctypes.data,v.ctypes.data,1 if pop else 2 if np.iscomplexobj(h) else 0)
        return v
    def layer(l,sign):
        for j in range(l%2,n-1,2):
            co,si=math.cos(stage[l,j]),sign*math.sin(stage[l,j])
            v2=v.reshape(-1,4,1<<j)
            x=v2[:,2,:].copy();y=v2[:,1,:].copy()
            if pop:v2[:,2,:]=co**2*x+si**2*y;v2[:,1,:]=co**2*y+si**2*x
            else:v2[:,2,:]=co*x-si*y;v2[:,1,:]=co*y+si*x
    for stage in t:
        for l in range(L):layer(l,1.)
        if not pop:v*=h
        for l in range(L-1,-1,-1):layer(l,-1.)
    return v
def marginal(v,m,b,pop=False):
    result=np.bincount(index(m,b),weights=v if pop else abs(v)**2,minlength=1<<m)
    assert abs(result.sum()-1.)<1e-9 and min(result)>=-1e-13
    return result
def dist(p,q):return float(np.linalg.norm(np.sqrt(p.clip(min=0))-np.sqrt(q.clip(min=0)))/math.sqrt(2))
def spectrum(v):
    m=(v.size.bit_length()-1)//2
    w=v.reshape(1<<m,1<<m)
    # Use total-number blocks; no alignment assumptions about the compressed MPS.
    index=np.array([i.bit_count() for i in range(1<<m)])
    sel=np.argwhere(abs(w)>1.e-8)
    if not len(sel):raise AssertionError
    a,b=sel[0];N=index[a]+index[b]
    s=np.hstack([np.linalg.svd(w[np.ix_(index==r,index==N-r)],compute_uv=False)
                 for r in range(max(0,N-m),min(m,N)+1)])
    p=np.sort(s*s)[::-1];assert abs(p.sum()-1)<1.e-9
    return dict(rank999=int(np.searchsorted(np.cumsum(p),.999)+1),
                rank99=int(np.searchsorted(np.cumsum(p),.99)+1),
                entropy=float(-p[p>0]@np.log2(p[p>0])),tail16=float(p[16:].sum()))
class MPS:
    """Orthogonality center moved along each layer, two-site SVD on active links."""
    def __init__(self,n,z,cap):
        self.tensors=[np.eye(2)[(z>>j)&1].reshape(1,2,1) for j in range(n)]
        self.cap=cap;self.left=True;self.max_discard=0.;self.max_bond=1;self.angle=0.
    def pair(self,i,theta,p):
        if not self.left:
            a=self.tensors[i+1].transpose(2,1,0);b=self.tensors[i].transpose(2,1,0)
            theta=-theta
        else:a,b=self.tensors[i:i+2]
        h,k=a.shape[0],b.shape[2]
        if theta or p!=1:
            t=a.reshape(2*h,-1)@b.reshape(-1,2*k)
            if theta:
                c,s=math.cos(theta),math.sin(theta)
                x=t[0::2,k:].copy();y=t[1::2,:k].copy()
                t[0::2,k:]=c*x-s*y;t[1::2,:k]=s*x+c*y
            if p!=1:t[1::2,k:]*=p
            try:u,s,v=np.linalg.svd(t,full_matrices=False)
            except np.linalg.LinAlgError:
                from scipy.linalg import svd
                u,s,v=svd(t,full_matrices=False,lapack_driver='gesvd')
            r=min(self.cap,max(1,np.count_nonzero(s>1.e-14)))
            tail=float(s[r:]@s[r:])
            self.max_discard=max(self.max_discard,tail)
            self.angle+=math.asin(math.sqrt(min(1.,tail)))
            self.max_bond=max(self.max_bond,r)
            aa=u[:,:r].reshape(h,2,r)
            bb=((s[:r]/np.linalg.norm(s[:r]))[:,None]*v[:r]).reshape(r,2,k)
        else:
            q,r=np.linalg.qr(a.reshape(2*h,-1))
            aa=q.reshape(h,2,-1)
            bb=(r@b.reshape(-1,2*k)).reshape(-1,2,k)
        if not self.left:aa,bb=bb.transpose(2,1,0),aa.transpose(2,1,0)
        self.tensors[i],self.tensors[i+1]=aa,bb
    def sweep(self,t,p=1.):
        n=len(self.tensors)
        for i in range(n-1) if self.left else range(n-2,-1,-1):self.pair(i,t[i],p)
        self.left=not self.left
    def evolve(self,t,phi):
        if phi!=math.pi:self.tensors=[v.astype(complex) for v in self.tensors]
        for stage in t:
            for row in stage:self.sweep(row)
            self.sweep(np.zeros(stage.shape[1]),-1. if phi==math.pi else np.exp(1j*phi))
            for row in stage[::-1]:self.sweep(-row)
        return self
    def dense(self):
        # Contract the halves separately, then join them at the central bond.
        t=self.tensors;n=len(t)//2
        a=np.ones((1,1))
        for v in t[:n]:a=(a@v.reshape(v.shape[0],-1)).reshape(-1,2,v.shape[2]).transpose(1,0,2).reshape(-1,v.shape[2])
        w=np.ones((1,1))
        for v in reversed(t[n:]):w=(w@v.transpose(1,0,2).reshape(-1,v.shape[2]).T).reshape(-1,v.shape[0])
        x=(w@a.T).ravel()
        assert abs(np.linalg.norm(x)-1)<1e-9
        return x
    def draw(self,rng):
        # Sample from the side holding the center, leaving right-isometries behind.
        sites=self.tensors if self.left else [t.transpose(2,1,0) for t in reversed(self.tensors)]
        ans=0;v=np.ones(1)
        for j,t in enumerate(sites):
            cand=(v@t.reshape(t.shape[0],-1)).reshape(2,t.shape[2]);p=np.sum(abs(cand)**2,axis=1)
            bit=int(rng.random()>=p[0]/p.sum());v=cand[bit]/math.sqrt(p[bit])
            ans|=bit<<(j if self.left else len(sites)-1-j)
        return ans
def test():
    rng=np.random.default_rng(817212)
    worst=np.zeros(5);cases=0
    for m in range(2,7):
        for K in [1,2,m]:
            b=m//2 if m%2==0 else 1;z=int(rng.integers(1<<(2*m)))
            a,u=rng.uniform(.2,1.3),rng.uniform(0,1.)
            t=schedule(m,b,a,u,K)
            for r in range(K):
                for i in range(2*m-1):
                    delta=a*(-1 if r%2 and not i%2 else 1)*(1+.35*math.sin((2*r+i%2)*(i+1)))*2.**(-u*(i//(2*(m//b))))
                    assert np.isclose(delta,t[r,i%2,i])
            for phi in [np.pi,.5*np.pi,1.781]:
                v=dense(z,t,phi,False,False);w=dense(z,t,phi)
                state=MPS(2*m,z,1<<m).evolve(t,phi)
                pop=dense(z,t,phi,True,False)
                pm=marginal(v,m,b);brute=np.zeros(1<<m)
                for h,s in enumerate(v):
                    ix=sum(((h>>(2*k))&1)<<i for k,i in enumerate(order(m,b)))
                    brute[ix]+=abs(s)**2
                identity=np.zeros(1<<(2*m));identity[z]=1.
                worst=np.maximum(worst,[np.max(abs(w-v)),np.max(abs(v-state.dense())),
                    np.max(abs(pop-dense(z,t,phi,True))),np.max(abs(dense(z,t,0.)-identity)),np.max(abs(brute-pm))])
                cases+=1
    assert max(worst)<1.e-10,worst
    print('Checks',cases,'dense accelerator, MPS, dephased, identity, A marginal',worst,flush=True)
    return worst
def run(config):
    m,b,x,xp,a,u,K,phi=config
    t=schedule(m,b,a,u,K)
    z=label(x,xp,m,b);v=dense(z,t,phi)
    pm=marginal(v,m,b);pp=marginal(dense(z,t,phi,True),m,b,True)
    out=dict(m=m,b=b,x=int(x),xp=int(xp),a=a,u=u,K=K,phi=phi,
        **spectrum(v),deph=dist(pm,pp),pchange=1.-float(pm[x]))
    out['mps']={}
    for chi in (8,16,32):
        state=MPS(2*m,z,chi).evolve(t,phi)
        w=state.dense()
        out['mps'][str(chi)]=dict(H=dist(pm,marginal(w,m,b)),fidelity=float(abs(np.vdot(v,w))**2),
            max_omitted=state.max_discard,max_bond=state.max_bond)
    return out
def display(r):
    print('m%d b%d x%d x2 %d K%d a%.3g u%.2g phi%.3g r%d S%.4g Hdeph %.7g pchange %.5g'%(r['m'],r['b'],r['x'],r['xp'],r['K'],r['a'],r['u'],r['phi'],r['rank999'],r['entropy'],r['deph'],r['pchange']),
          *['H%s=%.7g'%(k,v['H']) for k,v in r['mps'].items()],flush=True)
def suite():
    for m in [4,6,8,10]:
        for x,xp in [(0,(1<<m)-1),(sum(1<<j for j in range(0,m,2)),)*2]:
            for K in ([1,2,m,2*m] if not x else [m]):
                for phi in ([math.pi,math.pi/2] if m<10 else [math.pi]):
                    yield (m,1,x,xp,.8,0.,K,phi)
def experiment(config):
    from roots import Grid
    import truth
    tag,name,m,b,xseed,nrows,a,u,K,phi,lam=config
    g=Grid(m//b,b)
    if name=='uniform':ids=np.random.default_rng(xseed).integers(g.M,size=(nrows,2))
    else:ids=g.labels(truth.data(name,g,2*nrows,xseed)).reshape(nrows,2)
    t=schedule(m,b,a,u,K);caps=(16,32)
    pooled={'exact':[], 'deph':[],'input':[]}
    for cap in caps:pooled['chi'+str(cap)]=[]
    stats=[]
    for x,y in ids:
        z=label(x,y,m,b);v=dense(z,t,phi)
        p=marginal(v,m,b);pop=marginal(dense(z,t,phi,True),m,b,True)
        P=np.eye(1,1<<m,int(x)).ravel()
        stats.append([spectrum(v)['rank999'],float(1.-p[x])])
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
def show_pool(r):
    tag,name,m,b,seed,n,a,u,K,phi,w=r['setup']
    print('%s %s m%d b%d n%d a%.3g u%.2g K%d phi%.4g w%.4g medrank%.1f maxrank%d pchange%.3g'%(tag,name,m,b,n,a,u,K,phi,w,r['ranks'][0],r['maximum'],r['ranks'][1]),
      *['%s=%.6g/%.6g/%.6g'%(key,d['mean'],d['pooled'],d['mixed']) for key,d in r['result'].items()],flush=True)
def stress_pool():
    for j,(name,m,b) in enumerate([('joint',6,1),('chain',8,2)]):
        for K in [2,m,2*m]:
            yield ('strong',name,m,b,9814252071+j,32,.8,0.,K,math.pi,1.)
    yield ('strong_matched', 'chain', 8, 2, 9814252072, 32, .8, 1., 8, math.pi/2, 1.)
def fitted_pool():
    policy=json.loads((ROOT/'ip_calibration.json').read_text())['policy']
    for j,(name,m,b) in enumerate([('joint',6,1),('chain',8,2)]):
        for n,settings in policy.items():
            keys=['multi'] if settings['multi']==settings['grow'] else ['multi','grow']
            for key in keys:
                s,l=settings[key]
                phi=math.pi if s['mode']=='cz' else math.pi/2
                yield (key+'_'+n,name,m,b,9814252071+j,32,s['a'],s['u'],s['K'] or m,phi,l)
def compare_tables():
    from ip import Grid,Pulse,tables
    rng=np.random.default_rng(3915251)
    err=0.;num=0
    for d,b in [(2,2),(4,1),(3,2)]:
        g=Grid(d,b)
        for mode in ('cz','cs','deph'):
            s=Pulse(mode,.74,1.,0)
            for K,T in tables(g,s,[1,2,3,0]).items():
                t=schedule(g.m,b,s.a,s.u,K or g.m)
                for x,xp in rng.integers(g.M,size=(6,2)):
                    z=label(x,xp,g.m,b);pop=mode=='deph'
                    ref=marginal(dense(z,t,s.phase(),pop),g.m,b,pop)
                    err=max(err,np.max(abs(ref-T[x+g.M*xp])))
                    num+=1
    print('Cross-checks of register A with compact sector code',num,'maximum error',err)
    assert err<1.e-12
def check_saved(rows,saved):
    for r,s in zip(rows['single'],saved['single'],strict=True):
        assert abs(r['entropy']-s['entropy'])<1e-8 and r['rank999']==s['rank999']
        assert abs(r['deph']-s['deph'])<1e-8
        for c in r['mps']:assert abs(r['mps'][c]['H']-s['mps'][c]['H'])<2e-6,(r,s)
    for r,s in zip(rows['pool'],saved['pool'],strict=True):
        assert list(r['setup'])==list(s['setup']) and r['maximum']==s['maximum']
        for k in r['result']:
            for what in ['mean','maximum','pooled','mixed']:
                assert abs(r['result'][k][what]-s['result'][k][what])<2e-6,(r['setup'],k,what)
    for r,s in zip(rows['long'],saved['long'],strict=True):
        for k in ('H16_bound','H32_bound','H1632_bound'):
            assert abs(r[k]-s[k])<1.e-5,(r,s)
def main():
    from iprank_bounds import show_bounds,configs as long_configs,check_pair
    path=Path(__file__).with_suffix('.json')
    if '--read' in sys.argv:
        results=json.loads(path.read_text())
        for row in results['single']:display(row)
        for row in results['pool']:show_pool(row)
        show_bounds(results['long'])
        return
    test()
    if (ROOT/'libxc.so').exists():compare_tables()
    if '--check' in sys.argv:return
    rows={'single':[],'pool':[]}
    with ProcessPoolExecutor(3) as pool:
        for row in pool.map(run,suite()):rows['single'].append(row);display(row)
        configs=list(stress_pool())+list(fitted_pool())
        for row in pool.map(experiment,configs):rows['pool'].append(row);show_pool(row)
        rows['long']=list(pool.map(check_pair,long_configs()))
        show_bounds(rows['long'])
    if '--save' in sys.argv:path.write_text(json.dumps(rows,indent=1))
    else:check_saved(rows,json.loads(path.read_text()))
if __name__=='__main__':main()
