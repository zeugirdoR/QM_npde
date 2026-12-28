"""Direct joint laws and all-outcome decoding on a Cartesian grid."""
import json,ctypes,subprocess,sys,time
from pathlib import Path
import numpy as np
from scipy.fft import fftn,ifftn
from roots import Grid
import truth,fast_control,overlap as o

def build():
    subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC','dense.cpp','-o','joint.so'],check=True)
    lib=ctypes.CDLL(str(Path('joint.so').resolve()))
    P=ctypes.c_void_p;I=ctypes.c_int
    lib.evolve_dense.argtypes=[I,P,I,P,P,P];lib.evolve_dense.restype=None
    lib.decode.argtypes=[I,I,P,P];lib.decode.restype=None
    return lib

def routevec(s):
    d=s.copy();d[0]+=1 if d[0]>=0 else -1
    return d/np.linalg.norm(d)
def pilot(n):
    return (n+.5)/(n.sum()+.5*len(n))
def legacy(n):
    f=n-n.mean()
    return f/np.linalg.norm(f) if np.any(f) else np.ones(len(n))/np.sqrt(len(n))
def decode(g,T):
    assert T.flags.c_contiguous and T.dtype==np.complex128 and T.shape==(g.M,g.M)
    q=np.zeros(g.M);lib.decode(g.m,g.bits,T.ctypes.data,q.ctypes.data)
    assert abs(q.sum()-1)<1e-9
    return q/q.sum()
def reflect(T,v):
    u=T@v.conj()
    z=-2*u+2*v*np.vdot(v,u)
    for i in range(0,len(v),96):
        j=slice(i,i+96)
        T[j]+=z[j,None]*v[None,:]+v[j,None]*z[None,:]
def joint(g,s,mode,check=False,return_state=False):
    D=g.M;shape=(g.B,)*g.d
    v=np.ascontiguousarray(ifftn(s.reshape(shape),norm='ortho').ravel(),complex)
    T=np.empty((D,D),complex);seq=o.sequence(mode,g.m)
    perms=np.ascontiguousarray([o.perm(D,p) for p,t in seq],dtype=np.int32)
    angles=np.array([t for p,t in seq])
    lib.evolve_dense(D,v.ctypes.data,len(seq),perms.ctypes.data,angles.ctypes.data,T.ctypes.data)
    reflect(T,v)
    if check:
        M=o.direct(v,seq);assert np.max(abs(M-T))<1e-12
        exact=fftn(M.reshape(shape*2),norm='ortho').reshape(D,D)
    T=fftn(T.reshape(shape*2),norm='ortho',overwrite_x=True).reshape(D,D)
    T=np.ascontiguousarray(T)
    raw=decode(g,T)
    plain=np.einsum('ij,ij->i',T,T.conj()).real
    d=routevec(s)
    u=T@d
    for i in range(0,D,128):
        j=slice(i,i+128)
        T[j]-=2*u[j,None]*d[None,:]
    zero=abs(T[:,0])**2
    q=decode(g,T)
    if check:
        exact-=2*np.outer(exact@d,d)
        assert np.max(abs(T-exact))<1e-12
        r=np.zeros(D)
        for a in range(D):
            b=np.arange(D);x=sum(((((a>>j)+(b>>j))%g.B)<<j) for j in range(0,g.m,g.bits))
            r[x]+=abs(exact[a])**2
        assert max(abs(r-q))<1e-12
        projected=fftn((M@v.conj()).reshape(shape),norm='ortho').ravel()
        assert max(abs(zero-abs(projected)**2))<1e-12
    if return_state:return T
    return raw,q,plain,float(zero.sum())

def test():
    rng=np.random.default_rng(83032)
    for g in [Grid(3,1),Grid(2,2),Grid(3,2),Grid(2,3),Grid(4,2)]:
        for mode in ['base','AB','weak','wide','wide_rev']:
            s=rng.normal(size=g.M);s/=np.linalg.norm(s)
            raw,q,plain,r=joint(g,s,mode,True)
            if mode=='base':assert max(abs(q-s*s))<1e-12
    print('25 dense evolution, marginal, projection, routing and modular decoding checks passed',flush=True)

def metrics(g,W,q,seed):
    assert q.min()>=-1.e-13 and abs(q.sum()-1)<1.e-9
    q=q.clip(min=0.);q/=q.sum()
    H=lambda v:truth.assess(v,W)['H']
    rng=np.random.default_rng(seed)
    return [H(q)]+[float(np.mean([H(rng.multinomial(T,q)/T) for k in range(6)])) for T in (16*g.M,128*g.M)]

def bench(save=False):
    path=Path('routed.json');old=json.load(open('wide.json'));rows=[];start=time.monotonic()
    for case,d,b in truth.CASES:
        g=Grid(d,b);W=truth.continuous_weights(case,g)
        for r in old:
            if r['case']!=case:continue
            N,seed=r['n'],r['seed'];X=truth.data(case,g,N,seed);n=g.counts(X)
            ctrl=fast_control.fit(g,X); H=lambda q:metrics(g,W,q,seed+233333)
            assert abs(H(ctrl)[0]-r['grid'])<1.e-10
            res={'select':H(ctrl),'pilot':H(pilot(n)),'hist':H(n/N)}
            mass={}
            for key,s in [('old',legacy(n)),('root',np.sqrt(pilot(n)))]:
                raw,q,plain,m=joint(g,s,'wide')
                res[key+'_sum']=H(raw);res[key+'_routed']=H(q);res[key+'_marg']=H(plain)
                mass[key]=m
                if key=='old':assert abs(m-r['res']['wide'][3])<1.e-10
            rows.append(dict(seed=seed,n=N,case=case,res=res,mass=mass))
            if len(rows)%6==0:print(case,N,len(rows),round(time.monotonic()-start,3),flush=True)
    if save:path.write_text(json.dumps(rows,separators=(',',':')))
    else:
        old=json.loads(path.read_text());assert len(rows)==len(old)
        for x,y in zip(rows,old):
            assert x['seed']==y['seed']
            for k in x['res']:assert np.allclose(x['res'][k],y['res'][k],rtol=0,atol=1.e-10)
    return rows
def summary(rows):
    for name in ['ALL']+[s[0] for s in truth.CASES]:
        r=[k for k in rows if name=='ALL' or k['case']==name]
        print(name,len(r),'exact / 16D / 128D')
        for k in rows[0]['res']:print(k,np.round(np.mean([x['res'][k] for x in r],0),7))
        print('sector zero mass old,root',np.round(np.mean([list(x['mass'].values()) for x in r],0),7))
if __name__=='__main__':
    if '--read' in sys.argv:summary(json.load(open('routed.json')))
    else:
        lib=build();test()
        if '--test' not in sys.argv:summary(bench('--save' in sys.argv))
