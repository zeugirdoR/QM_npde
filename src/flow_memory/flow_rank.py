"""Independent dense checks, exact terminal marginal recursion and rank diagnostics."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
import sys,json
from pathlib import Path
from functools import lru_cache
import numpy as np

LAYOUTS=('tree','cascade','butterfly')
def initial(m,seed):
    rng=np.random.default_rng(1828000+200*m+seed)
    th=np.arctan(rng.normal(size=(m,2)))
    phase=1.5*np.sin(th[:,0])**2
    prob=.5*(1-np.sin(th[:,0]))
    a=(rng.random(m)<prob).astype(int)
    t=np.pi/4-.5*th[:,1]
    v=np.stack([np.cos(t),np.sin(t)],axis=1)
    frame=np.exp(.5j*phase[:,None]*np.array([-1,1]))
    v0=v*frame;v1=v[:,::-1]*frame
    outer=lambda w:w[:,:,None]*w[:,None,:].conj()
    conditional=np.where(a[:,None]==0,v0,v1)
    mixed=outer(v0)*(1-prob)[:,None,None]+outer(v1)*prob[:,None,None]
    return conditional,outer(conditional),mixed

def gate(g,d=.74):
    c=np.cos(g);s=-1j*np.sin(g);a=np.exp(-.5j*d);b=a.conjugate()
    return np.array([[a,0,0,0],[0,b*c,b*s,0],[0,b*s,b*c,0],[0,0,0,a]])

def edges(start,stop,t,layout):
    q=1<<t
    inc={'tree':q,'cascade':(q//2 if t%2 else q),'butterfly':1}[layout]
    return [(i,i+q) for b in range(start,stop,2*q) for i in range(b,min(b+q,stop-q),inc)]

def sweep(m,layout):
    return [edges(0,m,t,layout) for t in range((m-1).bit_length())]

def product(states):
    out=np.ones([1]*states[0].ndim,dtype=complex)
    for r in states:out=np.kron(out,r)
    return out

def apply(a,G,i,j):
    # Dense convention here uses site 0 as the most significant index.
    x=np.moveaxis(a,(i,j),(0,1))
    return np.moveaxis((G@x.reshape(4,-1)).reshape(x.shape),(0,1),(i,j))

def evolve(state,G,layers):
    m=state.shape[0].bit_length()-1
    h=state.reshape((2,)*(m*state.ndim))
    for group in layers:
        for i,j in group:
            h=apply(h,G,i,j)
            if state.ndim==2:h=apply(h,G.conj(),m+i,m+j)
    return h.reshape(state.shape)

def trace_to(r,sites):
    n=r.shape[0].bit_length()-1
    keep=list(sites);perm=keep+[i for i in range(n) if i not in keep]
    y=r.reshape((2,)*(2*n)).transpose(perm+[n+i for i in perm])
    k=1<<len(keep);u=(1<<n)//k
    return np.einsum('aibi->ab',y.reshape(k,u,k,u))

def marginal(inputs,G,layout,sites):
    """Any ordered k-site density matrix after a *single* sweep. No dense global state."""
    m=len(inputs)
    if len(set(sites))!=len(sites) or any(not 0<=i<m for i in sites):raise ValueError('Invalid sites')
    def visit(start,stop,h,keep):
        if not keep:return np.ones((1,1),complex)
        if h==0:return inputs[start]
        q=1<<(h-1);mid=min(start+q,stop)
        touched=set(keep)
        inc={'tree':q,'cascade':(q//2 if (h-1)%2 else q),'butterfly':1}[layout]
        offsets=sorted({(i-start)%q for i in keep})
        active=[(start+b,start+b+q) for b in offsets if b%inc==0 and start+b+q<stop]
        for i,j in active:touched.update((i,j))
        local=sorted(touched)
        left=[i for i in local if i<mid];right=[i for i in local if i>=mid]
        assert max(len(left),len(right))<=len(keep)
        rho=np.kron(visit(start,mid,h-1,left),visit(mid,stop,h-1,right))
        index={v:i for i,v in enumerate(local)}
        rho=evolve(rho,G,[[(index[i],index[j]) for i,j in active]])
        return trace_to(rho,[index[i] for i in keep])
    return visit(0,m,(m-1).bit_length(),list(sites))

def closure(inputs,G,layers):
    """Update all one-site reduced states under the product assumption."""
    out=inputs.copy()
    for group in layers:
        for i,j in group:
            r=G@np.kron(out[i],out[j])@G.conj().T
            out[i]=trace_to(r,[0]);out[j]=trace_to(r,[1])
    return out

def signs(p):
    m=len(p).bit_length()-1
    return np.array([v[0]-v[1] for v in (p.reshape(-1,2,1<<(m-i-1)).sum(axis=(0,2)) for i in range(m))])

def sector(p):
    m=len(p).bit_length()-1
    return np.bincount(weights_of_basis(m),weights=p)
@lru_cache(None)
def weights_of_basis(m):
    return np.array([i.bit_count() for i in range(1<<m)],int)

def checks():
    rng=np.random.default_rng(684883)
    mx=0.;count=0;hist=0.;first=0.;second=[];pair=[];trials=0
    for m in [3,5,6,7,8]:
        for seed in range(3):
            _,_,init=initial(m,seed)
            r0=product(init);w=sector(r0.diagonal().real)
            for g in [.25,.55]:
                G=gate(g)
                for layout in LAYOUTS:
                    layers=sweep(m,layout);r=r0;pro=init
                    for t in [1,2]:
                        r=evolve(r,G,layers);pro=closure(pro,G,layers);trials+=1
                        hist=max(hist,float(abs(sector(r.diagonal().real)-w).max()))
                        err=signs(r.diagonal().real)-(pro[:,0,0]-pro[:,1,1]).real
                        if t==2:
                            second.append(dict(layout=layout,g=g,m=m,seed=seed,rms=float(np.mean(err**2)**.5)))
                            continue
                        first=max(first,float(abs(err).max()))
                        for k in range(1,min(4,m)+1):
                            sites=rng.choice(m,k,replace=False).tolist()
                            small=marginal(init,G,layout,sites);exact=trace_to(r,sites)
                            mx=max(mx,float(abs(small-exact).max()));count+=1
                        if layout=='butterfly':
                            meas=abs(r.diagonal().real)
                            prod=product([abs(z.diagonal().real) for z in pro])
                            pair.append(dict(g=g,m=m,seed=seed,tv=float(np.sum(abs(meas-prod))/2)))
    assert max(mx,hist,first)<1.e-11 and max(v['rms'] for v in second)>.01
    return dict(dense_states=trials,subsets=count,subset_error=mx,hist_error=hist,mean_error=first,
                second_sweep=second,independent_tv=pair)

def stress():
    runs=[]
    for m in (8,15,16):
        split=1<<((m-1).bit_length()-1)
        for seed in range(5):
            v,init,_=initial(m,seed)
            y0=product(v);w=sector(abs(y0)**2);z0=signs(abs(y0)**2)
            for g in [.25,.55]:
                G=gate(g)
                for layout in LAYOUTS:
                    layers=sweep(m,layout);y=y0;pro=init.copy()
                    for t in [1,2,3]:
                        y=evolve(y,G,layers);pro=closure(pro,G,layers)
                        z=signs(abs(y)**2);err=z-(pro[:,0,0]-pro[:,1,1]).real
                        p=np.linalg.svd(y.reshape(1<<split,-1),compute_uv=False)**2
                        p=p/p.sum()
                        def rms(x):return float(np.mean(x*x)**.5)
                        row=dict(m=m,seed=seed,g=g,layout=layout,sweeps=t,split=split,
                            r999=int(np.searchsorted(p.cumsum(),.999))+1,tail16=float(p[16:].sum()),
                            entropy=float(-p@np.log2(np.maximum(p,1e-300))),rms_error=rms(err),
                            response=rms(z-z0),max_mean_error=float(abs(err).max()),
                            sector_error=float(abs(sector(abs(y)**2)-w).max()))
                        if t==1:assert row['max_mean_error']<1.e-11
                        assert row['sector_error']<1.e-11
                        runs.append(row)
    return runs

def report(res):
    chk=res['checks'];print({k:v for k,v in chk.items() if not isinstance(v,list)})
    for g in [.25,.55]:
        h=[r['rms'] for r in chk['second_sweep'] if r['m']==8 and r['layout']=='butterfly' and r['g']==g]
        d=[r['tv'] for r in chk['independent_tv'] if r['m']==8 and r['g']==g]
        print('Unconditional m=8 butterfly',g,'second pass error',np.median(h),'TV',np.median(d))
    if 'stress' not in res:return
    print('Max conditional mean error after 1 sweep', max(r['max_mean_error'] for r in res['stress'] if r['sweeps']==1))
    print('Max sector error', max(r['sector_error'] for r in res['stress']))
    print('g m layout sweeps R999 tail16 entropy response rms_error')
    for g in [.25,.55]:
        for m in (8,15,16):
            for layout in LAYOUTS:
                for t in (1,2,3):
                    rows=[r for r in res['stress'] if r['m']==m and r['g']==g and r['layout']==layout and r['sweeps']==t]
                    print(g,m,layout,t,*[round(float(np.median([r[k] for r in rows])),7)
                                     for k in ('r999','tail16','entropy','response','rms_error')])
if __name__=='__main__':
    f=Path(__file__).with_suffix('.json')
    if '--read' in sys.argv:res=json.loads(f.read_text())
    else:
        res=dict(checks=checks())
        if '--check' not in sys.argv:
            res['stress']=stress()
            if '--save' in sys.argv:f.write_text(json.dumps(res,indent=1)+'\n')
            else:
                old=json.loads(f.read_text())
                for a,b in zip(res['stress'],old['stress'],strict=True):
                    assert a['r999']==b['r999'] and abs(a['rms_error']-b['rms_error'])<1.e-10
    report(res)
