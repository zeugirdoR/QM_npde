"""Conditional-state tests and a finite-depth exact joint sampler for weakly broken charge."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
from functools import lru_cache
from pathlib import Path
import time,sys,json

def prepare(theta,rng):
    """Sample the inert record bits, retain the conditional pure input per charge."""
    th=np.asarray(theta,float).reshape(-1,2)
    a=(rng.random(len(th))<.5*(1.-np.sin(th[:,0]))).astype(np.int8)
    c=np.pi/4-.5*th[:,1]
    v=np.column_stack((np.cos(c),np.sin(c)))
    v[a==1]=v[a==1,::-1]
    return a,v

def gate(g,d,e):
    """Row and column order 00,01,10,11. Symmetric under wire exchange."""
    w=np.exp(-.5j*d)
    a=w*np.cos(e);b=w*np.sin(e)
    c=w.conjugate()*np.cos(g);f=-1j*w.conjugate()*np.sin(g)
    return np.array([[a,0,0,-b],[0,c,f,0],[0,f,c,0],[b,0,0,a]])

def edges(m,t):return [(j,j+1) for j in range(t%2,m-1,2)]

@lru_cache(12)
def schedule(m,L):
    # 'ready[i]' is the rightmost input in the most recent past cone of i.
    ready=list(range(m));todo=[[] for _ in range(m)]
    for t in range(L):
        for i,j in edges(m,t):
            k=max(ready[i],ready[j]);ready[i]=ready[j]=k
            todo[k].append(i)
    assert all(r<=i+L for i,r in enumerate(ready))
    return todo,ready

def stream(v,G,L,rng,forced=None):
    """Draw the conditional charge word, or replay a given word to get its probability."""
    m=len(v);todo,ready=schedule(m,L)
    active=np.ones(1,complex);start=peak=0;word=np.empty(m,np.int8);prob=1.
    toss=rng.random(m)
    for end,(c,s) in enumerate(v):
        active=np.concatenate((active*c,active*s))
        peak=max(peak,end+1-start)
        for i in todo[end]:
            assert start<=i<end
            t=active.reshape(-1,4,1<<(i-start))
            active=(G@t).ravel()
        while start<=end and ready[start]<=end:
            w=active.reshape(-1,2)
            a=np.vdot(w[:,0],w[:,0]).real;b=np.vdot(w[:,1],w[:,1]).real
            bit=int(toss[start]*(a+b)>=a) if forced is None else int(forced[start])
            word[start]=bit
            val=b if bit else a
            if not val:
                if forced is not None:return word,0.,peak
                raise ArithmeticError('Zero conditional branch')
            if forced is not None:prob*=val/(a+b)
            active=w[:,bit]/np.sqrt(val)
            start+=1
    assert peak<=L+1 and start==m
    return word,float(prob) if forced is not None else None,peak

def sample(theta,g,d,e,L,rng):
    """Full word, columns A,B. The internal sampler has no hardware feedback."""
    a,v=prepare(theta,rng)
    b,_,peak=stream(v,gate(g,d,e),L,rng)
    return np.column_stack((a,b))

def init(v):
    out=np.ones(1,dtype=complex)
    for a,b in v:out=np.concatenate((out*a,out*b))
    return out

def evolve(state,G,m,layer):
    # Fully materialized state. The low bit is site 0.
    for i,j in layer:
        if i>j:i,j=j,i
        if j==i+1:state=(G@state.reshape(-1,4,1<<i)).ravel()
        else:
            a=state.reshape((2,)*m)
            h,k=m-1-j,m-1-i
            y=np.moveaxis(a,[h,k],[0,1])
            state=np.moveaxis((G@y.reshape(4,-1)).reshape(a.shape),[0,1],[h,k]).ravel()
    return state

def z_means(state,m):
    p=abs(state)**2
    return np.asarray([np.diff(p.reshape(-1,2,1<<i).sum(axis=(0,2)))[0]*-1 for i in range(m)])

def checks():
    rng=np.random.default_rng(28217);err=0.;n=0;maxpeak=0;eperr=0.
    for m in [1,2,3,4,6,7,10,11]:
        th=np.arctan(rng.normal(size=(m,2)))
        _,v=prepare(th,rng)
        for e in [0.,.04,-.22]:
            G=gate(.55,.74,e);y=init(v);initial=z_means(y,m)
            for t in range(6):
                y=evolve(y,G,m,edges(m,t))
                if e==0.:eperr=max(eperr,float(abs((z_means(y,m)-initial).mean())))
                trials=range(len(y)) if m<=6 else rng.choice(len(y),size=12,p=abs(y)**2)
                for j in trials:
                    target=(j>>np.arange(m))&1
                    w,p,peak=stream(v,G,t+1,rng,target)
                    assert (w==target).all();maxpeak=max(maxpeak,peak)
                    err=max(err,float(abs(p-abs(y[j])**2)));n+=1
                assert sample(th,.55,.74,e,t+1,rng).shape==(m,2)
    assert err<1.e-12 and eperr<1.e-12
    return dict(probabilities=n,error=err,conservation_error=eperr,max_live=maxpeak)

def balanced(m):
    i=np.arange(1<<m,dtype=np.uint32)
    i=i[::2] # fix the side of site zero to eliminate complements
    p=np.zeros(len(i),np.int8)
    for j in range(m):p+=(i>>j&1).astype(np.int8)
    return i[p==m//2]

def cutinfo(y,m,side):
    side=int(side);perm=sorted(range(m),key=lambda i:(side>>i)&1)
    a=y.reshape((2,)*m).transpose([m-1-j for j in perm]).reshape(1<<(m//2),-1)
    p=np.linalg.svd(a,compute_uv=False)**2
    return dict(r999=int(np.searchsorted(p.cumsum(),.999))+1,
                entropy=float(-p@np.log2(np.maximum(p,1.e-300))),discarded16=float(p[16:].sum()))

def schedule_rank(m,seed,maxdepth=24):
    rng=np.random.default_rng(177703+seed*100+m);th=np.arctan(rng.normal(size=(m,2)))
    a,v=prepare(th,rng);z0=z_means(init(v),m);out=[]
    masks=balanced(m);g=.55;d=.74
    for name in ['path','irregular']:
        counts=np.zeros(len(masks),np.int16)
        states=[init(v),init(v)];gates=[gate(g,d,0.),gate(g,d,.04)]
        for t in range(maxdepth):
            layer=edges(m,t) if name=='path' else rng.permutation(m).reshape(-1,2).tolist()
            for i,j in layer:counts+=(((masks>>i)^(masks>>j))&1).astype(np.int16)
            states=[evolve(y,G,m,layer) for y,G in zip(states,gates)]
            L=t+1
            if L not in [1,2,4,8,12,16,24]:continue
            mean=[z_means(y,m) for y in states];best=int(counts.argmin());side=int(masks[best])
            for j,e in enumerate([0.,.04]):
                z=mean[j];stats=cutinfo(states[j],m,side)
                delta=z-mean[0]
                out.append(dict(m=m,seed=seed,L=L,layout=name,e=e,mask=side,crossings=int(counts[best]),**stats,
                                initial_M=float(z0.mean()),M=float(z.mean()),
                                centered_rms=float(np.std(z)),response_rms=float(np.mean((z-mean[0])**2)**.5),
                                centered_response_rms=float(delta.std()),
                                common_fraction=float(delta.mean()**2/np.mean(delta**2)) if j else None,
                                drift=float(z.mean()-z0.mean())))
            assert abs(mean[0].mean()-z0.mean())<1.e-11
    return out

def perf():
    rng=np.random.default_rng(91172);out=[]
    for m in (255,1023,4095):
        theta=np.arctan(rng.normal(size=(m,2)))
        for L in (2,4,6,8):
            timings=[]
            for j in range(4):
                t=time.perf_counter();a,v=prepare(theta,rng);b,_,peak=stream(v,gate(.55,.74,.04),L,rng)
                timings.append((time.perf_counter()-t)*1e3)
            out.append(dict(m=m,L=L,peak=peak,ms=float(np.median(timings[1:])),ones=int(a.sum()+b.sum())))
    return out

def summary(res):
    print(res['checks'])
    if 'stress' not in res:return
    for v in res.get('speed',[]):print(v)
    print('m=18 medians: L, crossings, R999, tail16, Z_sd, response_rms, drift, centered_response_rms')
    for graph in ['path','irregular']:
        for e in [0.,.04]:
            print(graph,e)
            for L in (1,2,4,8,12,16,24):
                rows=[q for q in res.get('stress',[]) if q['m']==18 and q['layout']==graph and q['L']==L and q['e']==e]
                if rows:print(L,*[round(float(np.median([q[k] for q in rows])),7) for k in ('crossings','r999','discarded16','centered_rms','response_rms','drift','centered_response_rms')])

if __name__=='__main__':
    f=Path(__file__).with_suffix('.json')
    if '--read' in sys.argv:res=json.loads(f.read_text())
    else:
        res={'checks':checks()}
        if '--check' not in sys.argv:
            res['stress']=[q for m in (10,14,18) for seed in range(3) for q in schedule_rank(m,seed)]
            res['speed']=perf()
            if '--save' in sys.argv:f.write_text(json.dumps(res,indent=1)+'\n')
            else:
                for a,b in zip(res['stress'],json.loads(f.read_text())['stress'],strict=True):
                    assert a['r999']==b['r999'] and abs(a['response_rms']-b['response_rms'])<1.e-9
    summary(res)
