"""A charge-preserving classical approximation to the quantum pair law, exact through a^2."""
import numpy as np, math, sys, json
from pathlib import Path
from xc_moments import chain,word,state

def rates(d,b,L,a,kappa=1.,u=0.,phi=np.pi):
    """r[j] is used only when the two exterior occupations disagree."""
    m=d*b
    i=np.arange(2*m-1)[None,:]
    ell=np.arange(L)[:,None]
    alpha=np.where(i%2==ell%2,1.,0.)*np.where(ell%2,kappa,1.)*np.exp2(-u*((i//2)//d))*(1+.35*np.sin(ell*(i+1)))
    return np.sin(2*a*alpha.sum(axis=0))**2*np.sin(phi*.5)**2

def draw(x,xp,d,b,r,rng,return_b=False):
    """One sample per pair, low-endian rows, randomized order independent per shot."""
    x=np.asarray(x,dtype=np.int64);xp=np.asarray(xp,dtype=np.int64)
    m=d*b
    if m>62 or x.ndim!=1 or x.shape!=xp.shape or len(r)!=2*m-1:
        raise ValueError('Use equally long vectors of labels with m ≤ 62 and 2m−1 rates.')
    if np.any((x<0)|(xp<0)|(x>=1<<m)|(xp>=1<<m)):raise ValueError('Out-of-range row')
    out=np.empty_like(x);outp=np.empty_like(x)
    direction=rng.random(len(x))<.5
    perm=chain(d,b)
    for flag in (False,True):
        ids=direction==flag;v=x[ids];w=xp[ids];k=len(v)
        z=[np.zeros(k,dtype=np.uint8)]
        for p in perm:
            z.extend((((v>>p)&1).astype(np.uint8),((w>>p)&1).astype(np.uint8)))
        z.append(np.zeros(k,dtype=np.uint8))
        for i in range(len(r)) if flag else reversed(range(len(r))):
            flip=(z[i]^z[i+3])&(z[i+1]^z[i+2])&(rng.random(k)<r[i])
            z[i+1]^=flip;z[i+2]^=flip
        out[ids]=sum(z[2*j+1].astype(np.int64)<<p for j,p in enumerate(perm))
        outp[ids]=sum(z[2*j+2].astype(np.int64)<<p for j,p in enumerate(perm))
    return (out,outp) if return_b else out

def step_law(p,r):
    """Small-grid exact symmetric classical sweep. Last axis indexes full chain labels."""
    n=len(r)+1;idx=np.arange(1<<n)
    if n>16 or p.shape[-1]!=len(idx):raise ValueError('Use small full chain laws')
    def sweep(order):
        q=np.array(p,dtype=float,copy=True)
        for i in order:
            exterior=(((idx>>(i-1))&1) if i else 0)^((idx>>(i+2))&1)
            swap=idx[(((idx>>i)&3)==1)&(exterior==1)]
            other=swap^(3<<i)
            delta=(q[...,other]-q[...,swap])*r[i]
            q[...,swap]+=delta;q[...,other]-=delta
        return q
    return .5*(sweep(range(n-1))+sweep(reversed(range(n-1))))

def conditional(x,xp,d,b,L,a,kappa=1.,u=0.,phi=np.pi,split=False):
    """Return the exact classical A marginal or both A and B marginals, small m."""
    m=d*b
    if m>8:raise ValueError('Reference routine restricted to m ≤ 8')
    z=word(int(x),int(xp),d,b)
    q=step_law(np.eye(1,1<<(2*m),z).ravel(),rates(d,b,L,a,kappa,u,phi))
    idx=np.arange(len(q))
    def marg(offset):
        ids=sum((((idx>>(2*j+offset))&1)<<p) for j,p in enumerate(chain(d,b)))
        return np.bincount(ids,weights=q,minlength=1<<m)
    return (marg(0),marg(1)) if split else marg(0)

def check():
    m=3;b=1;d=3;L=6;kappa=.85;u=0.;D=1<<(2*m)
    ans=[]
    for phi in (np.pi,np.pi/2):
        errors=[]
        for a in [.02,.01,.005,.0025]:
            r=rates(d,b,L,a,kappa,u,phi)
            direct=np.stack([abs(state(x,d,b,L,a,kappa,u,phi))**2 for x in range(D)])
            cheap=step_law(np.eye(D),r);v=.5*abs(cheap-direct).sum(1).max()
            errors.append(float(v))
            assert abs(cheap-cheap.T).max()<1.e-12 and abs(cheap.sum(1)-1).max()<1.e-12
        ratios=(np.array(errors[:-1])/errors[1:]).tolist()
        print('Phase / max column TV / successive ratios',phi,errors,ratios)
        assert 15.8<ratios[-1]<16.2
        ans.append(dict(phi=phi,tv=errors,ratios=ratios))
    rng=np.random.default_rng(513662079);n=100000;d=2;b=2;L=4;m=d*b;r=rates(d,b,L,.55,.9,1.,np.pi/2)
    x=np.full(n,13);xp=np.full(n,2);z=word(13,2,d,b)
    y,yp=draw(x,xp,d,b,r,rng,True)
    idx=sum(((((y>>p)&1)+2*((yp>>p)&1))<<(2*j)) for j,p in enumerate(chain(d,b)))
    q=step_law(np.eye(1,1<<(2*m),z).ravel(),r)
    emp=np.bincount(idx,minlength=len(q))/n
    tv=.5*abs(emp-q).sum();print('Empirical agreement TV, 100000 shots',tv)
    assert tv<.02
    qa,qb=conditional(13,2,d,b,L,.55,.9,1.,np.pi/2,True)
    assert .5*abs(np.bincount(y,minlength=1<<m)/n-qa).sum()<.02
    assert .5*abs(np.bincount(yp,minlength=1<<m)/n-qb).sum()<.02
    return dict(checks=ans,sampler_tv=float(tv))

if __name__=='__main__':
    path=Path(__file__).with_suffix('.json')
    if '--read' in sys.argv:print(path.read_text())
    else:
        row=check()
        if '--save' in sys.argv:path.write_text(json.dumps(row,indent=1))
        else:
            old=json.loads(path.read_text())
            for a,b in zip(row['checks'],old['checks'],strict=True):
                np.testing.assert_allclose(a['tv'],b['tv'],atol=1.e-11)
