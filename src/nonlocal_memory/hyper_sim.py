"""Independent ideal parity checks for nonlocal phase memory. Requires NumPy only."""
from pathlib import Path
import json, sys
import numpy as np


def bits(w):
    return (np.arange(1<<w)[:,None]>>np.arange(w)) & 1


def exact_cp(theta, P, sites, ysites):
    """Exact moment for any pairwise graph, sites give the parity support."""
    S=np.array(sorted(set(sites)),int)
    if len(S)==0: return 1.
    u=bits(len(S))
    J=np.setdiff1d(np.arange(len(theta)),S)
    p=np.sin(.5*theta[J])**2
    v=2*u-1
    d=.5*(v@P[np.ix_(S,S)].sum(axis=1))
    outside=v@P[np.ix_(S,J)]
    env=(1+p*np.expm1(1j*outside)).prod(axis=1)
    y=np.isin(S,ysites)
    phase=(1j**int(y.sum()))*(1.-2*((u[:,y].sum(1))%2))
    return float(np.prod(np.sin(theta[S]))*np.real(phase*np.exp(1j*d)*env).mean())


def generic(theta, f, sites, ysites, draws, rng, full=False):
    """Average a bounded parity estimator or sum it exactly for a small example."""
    w=len(theta)
    S=np.array(sorted(set(sites)),int)
    py=np.intersect1d(S,ysites)
    prob=np.sin(.5*theta)**2
    prob[S]=.5
    if full:
        z=bits(w)
        weights=np.where(z==1,prob,1.-prob).prod(axis=1)
    else:
        z=(rng.random((draws,w))<prob).astype(int)
    flipped=z.copy()
    flipped[:,S]^=1
    sign=1.-2*(z[:,py].sum(1)%2)
    value=np.prod(np.sin(theta[S]))*sign*np.real((1j**len(py))*np.exp(1j*(f(z)-f(flipped))))
    assert abs(value).max()<1.000000000001
    return float(value@weights if full else value.mean())


def read(theta, f, ysites):
    """Independent state-vector preparation and terminal X/Y measurements."""
    w=len(theta)
    Z=bits(w)
    state=np.where(Z==1,np.sin(theta/2),np.cos(theta/2)).prod(1)*np.exp(1j*f(Z))
    v=state.copy()
    for j in range(w):
        t=v.reshape(-1,2,1<<j)
        a=t[:,0].copy()
        b=t[:,1]*(-1j if j in ysites else 1)
        t[:,0]=(a+b)/np.sqrt(2)
        t[:,1]=(a-b)/np.sqrt(2)
    p=abs(v)**2
    assert abs(p.sum()-1)<1.e-12
    return state,p


def pairs(m):
    return [[4*a,4*a+2] for a in range(m)]+[[4*b+1,4*b+3] for b in range(m)]


def signs(m,rng=None):
    a=np.arange(m)[:,None];b=np.arange(m)[None,:]
    g=(-1)**(a+b+1+a*b) if rng is None else rng.choice([-1,1],(m,m))
    np.fill_diagonal(g,0)
    return g


def matrix(g,eta,phi,sigma):
    P=np.zeros((4*len(g),4*len(g)))
    for r in (1,2,3):
        P[::4,r::4]=sigma[r-1]*(eta*(1 if r!=2 else -1)*g+phi*np.eye(len(g)))
    return P+P.T


def pairlaw(theta,P):
    """All joint probabilities of (A_0,...,A_{m-1},B_0,...,B_{m-1})."""
    m=len(theta)//4
    y=np.arange(0,4*m,4)
    obs=pairs(m)
    out=np.empty(1<<(2*m))
    for u in range(len(out)):
        S=[j for i,pair in enumerate(obs) if (u>>i)&1 for j in pair]
        out[u]=exact_cp(theta,P,S,y)
    # Unnormalized Walsh transform, then divide by the table size.
    for j in range(2*m):
        row=out.reshape(-1,2,1<<j)
        a,b=row[:,0].copy(),row[:,1].copy()
        row[:,0]=a+b
        row[:,1]=a-b
    out/=len(out)
    assert out.min()>-5e-13 and abs(out.sum()-1.)<5e-13
    p=np.maximum(out,0.)
    return p/p.sum()


def check():
    rng=np.random.default_rng(9034521)
    errors=dict(moment=0., bounded=0., pairlaw=0.)
    tested=0
    for m in (2,3):
        w=4*m
        Y=np.arange(0,w,4)
        Z=bits(w)
        words=np.sum(((Z[:,0::4]^Z[:,2::4])+((Z[:,1::4]^Z[:,3::4])<<m))<<np.arange(m),axis=1)
        for j in range(8):
            theta=rng.uniform(-2.7,2.7,w)
            eta=rng.uniform(-2,2)
            if j==0:
                theta[:]=np.pi/2;eta=np.pi
            if j==1: eta=0.
            g=signs(m,rng if j>=4 else None)
            P=matrix(g,eta,float(rng.uniform(-2.,2.)),rng.choice([-1,1],3))
            f=lambda z:.5*((z@P)*z).sum(1)
            _,p=read(theta,f,Y)
            ref=np.bincount(words,weights=p,minlength=1<<(2*m))
            joint=pairlaw(theta,P)
            errors['pairlaw']=max(errors['pairlaw'],float(abs(joint-ref).max()))
            for mask in range(1,1<<(2*m)):
                S=[i for l,pair in enumerate(pairs(m)) if (mask>>l)&1 for i in pair]
                target=p@(1-2*(Z[:,S].sum(1)%2))
                exact=exact_cp(theta,P,S,Y)
                b=generic(theta,f,S,Y,0,rng,True)
                errors['moment']=max(errors['moment'],abs(exact-target))
                errors['bounded']=max(errors['bounded'],abs(b-target))
                tested+=1
    assert max(errors.values())<5.e-13
    return tested,errors


def study():
    checks,errors=check()
    rng=np.random.default_rng(470159)
    m,k=3,4
    w=m*k
    theta=rng.uniform(.78,1.48,w)
    eta=.57
    phi=.72; sigma=[1,-1,1]
    P=matrix(signs(m),eta,phi,sigma)
    y=np.arange(0,w,k)
    f=lambda z:.5*((z@P)*z).sum(1)
    v,p=read(theta,f,y)
    t=v.reshape(-1,1<<k)
    purity=np.linalg.norm(t.conj().T@t)**2
    assert purity<.999
    sample=dict(eta=eta,phi=phi,sigma=sigma,theta=theta.tolist(),purity=float(purity))
    a,b,c=pairs(m)[0],pairs(m)[m+1],pairs(m)[m+2]
    S,T,U=a+b,a+c,b+c
    m1,m2,joint=[exact_cp(theta,P,z,y) for z in (S,T,U)]
    sample.update(means=[m1,m2],joint=joint,covariance=joint-m1*m2)
    sample['MC']=generic(theta,f,S,y,100000,rng)
    sample['MC_joint']=generic(theta,f,U,y,100000,rng)
    assert abs(sample['MC']-m1)<.015 and abs(sample['MC_joint']-joint)<.015
    def nonlinear(z):
        return f(z)+1.12*z[:,1]*z[:,2]*z[:,9]-.75*z[:,3]*z[:,0]*z[:,6]
    _,q=read(theta,nonlinear,y)
    ref=float(q@(1-2*(bits(w)[:,S].sum(1)%2)))
    alt=generic(theta,nonlinear,S,y,0,rng,True)
    assert abs(ref-alt)<1.e-13
    return dict(checks=checks,errors=errors,example=sample,cubic_error=abs(ref-alt))


if __name__=='__main__':
    path=Path(__file__).with_suffix('.json')
    db=study()
    if '--save' in sys.argv:path.write_text(json.dumps(db,indent=1)+'\n')
    elif path.exists():
        old=json.loads(path.read_text())
        assert db['checks']==old['checks']
        for key in ('means','joint','purity','covariance','MC','MC_joint'):
            assert np.allclose(old['example'][key],db['example'][key],atol=1e-11)
    print(json.dumps(db,indent=1))
