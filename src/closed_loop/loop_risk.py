"""Pooled Hellinger risk with i.i.d. pairs, one pass and all rows counted."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[name]='1'
from itertools import product
from pathlib import Path
from math import pi,sin,cos,sqrt,exp,acos
from functools import lru_cache
import json,sys
import numpy as np

def rotation(angles):
    R=np.ones((1,1))
    for t in angles:R=np.kron([[cos(t),-sin(t)],[sin(t),cos(t)]],R)
    return R

def transfer(angles,energy,L,phi,masks=None):
    """Matrices with columns indexed by *input* orientation in one orbit."""
    R=rotation(angles)
    D=np.exp((1j*phi)*np.asarray(energy))
    dim=len(R)
    if masks is None:masks=[0]*(2*L-1)
    T=np.eye(dim,dtype=complex)
    def zm(v):
        return np.array([(-1)**((j&v).bit_count()) for j in range(dim)])
    for j in range(L):
        A=R if j%2==0 else R.T
        T=A.T@((D*zm(masks[2*j]))[:,None]*(A@T))
        if j<L-1:T=zm(masks[2*j+1])[:,None]*T
    p=np.abs(T)**2
    assert max(np.max(abs(p.sum(0)-1)),np.max(abs(p.sum(1)-1))) < 4e-13
    deph=np.linalg.matrix_power((R*R).T@(R*R),L)
    shift=R@R
    mid=(R*R).T@np.linalg.matrix_power(shift*shift,L-1)@(R*R)
    return {'coh':p,'deph':deph,'mid':mid,'cut':np.linalg.matrix_power(np.abs(R.T @ (D[:,None]*R))**2,L)}

def parity(d,mask=None):
    return np.array([(-1)**((j if mask is None else j&mask).bit_count()) for j in range(1<<d)])

@lru_cache(None)
def orbit(d,diff):
    """Binary pair orbit, orientation equals the upper row's differing bits."""
    sites=[k for k in range(d) if (diff>>k)&1]
    x=np.array([sum(((j>>i)&1)<<k for i,k in enumerate(sites)) for j in range(1<<len(sites))])
    edges=[(i,i+1) for i in range(d-1)]+([(d-1,0)] if d>2 else [])
    energy=np.zeros(len(x))
    for i,j in edges:
        if (diff>>i)&(diff>>j)&1:energy+=((x>>i)^(x>>j))%2==0
    idx=(np.arange(1<<d)[(np.arange(1<<d)&diff)==0,None]|x)
    return len(sites),idx,idx^diff,energy

def population(p,t,phi,L):
    d=(len(p)-1).bit_length();assert len(p)==1<<d
    out={k:np.zeros_like(p) for k in ('coh','deph','mid','cut')}
    for diff in range(1<<d):
        w,x,y,e=orbit(d,diff)
        initial=p[x]*p[y]
        for k,P in transfer([t]*w,e,L,phi).items():
            v=initial@P.T
            out[k][x]+=.5*v
            out[k][y]+=.5*v
    for k,q in out.items():
        assert abs(q.sum()-1)<1e-12 and min(q)>-1e-15
        for j in range(d):assert abs((q-p)@parity(d,1<<j))<3.e-13
        assert np.sum(q*np.log(q))<=np.sum(p*np.log(p))+2.e-13
    return out

def pair_risk(p,q,n):
    """E[H^2(p,C/n)] via exact degree-n probability generating polynomials."""
    assert n%2==0
    g0=1-2*q+p*p;g1=2*(q-p*p);g2=p*p
    assert min(np.min(g0),np.min(g1))>=-1.e-13
    # Product of n/2 trinomials. Direct convolution avoids transform cancellation.
    rows=np.ones((len(q),1))
    for i in range(n//2):
        updated=np.zeros((len(q),rows.shape[1]+2))
        for j,coef in enumerate([g0,g1,g2]):updated[:,j:j+rows.shape[1]]+=coef[:,None]*rows
        rows=updated
    assert max(abs(rows.sum(1)-1))<1.e-11
    return float(1-np.sqrt(p)@rows@np.sqrt(np.arange(n+1)/n))

def dist(p,q):return float(np.linalg.norm(np.sqrt(p)-np.sqrt(q))/sqrt(2))
def scores(p,q):
    return dict(pop_H=dist(p,q),H2={str(n):pair_risk(p,q,n) for n in (16,64,256)})
def risk_case(d,eta,t,phi,L):
    spin=parity(d);p=(1+eta*spin)/(1<<d)
    out=population(p,t,phi,L)
    half=population((p+1/len(p))/2,t,phi,L)
    results={}
    for k,q in dict(hist=p,**out).items():
        mu=float(q@spin)
        leakage=np.linalg.norm(q-(1+mu*spin)/len(p))
        if k!='hist':assert max(abs(half[k]-(q+1/len(p))/2))<5.e-13
        results[k]=dict(gain=mu/eta,leakage=float(leakage),**scores(p,q))
    return dict(d=d,eta=eta,t=t,phi=phi,L=L,results=results)

def matching(gamma,d,L):
    """Choose dephased angle to match parity when physically possible."""
    if not (2.**(1-d)-1e-12<=gamma<=1+1e-12):return None
    lo,hi=0.,pi/4
    for _ in range(60):
        t=(lo+hi)/2;prob=.5*(1-cos(2*t)**(2*L))
        val=(1-prob)**d+prob**d
        if val>gamma:lo=t
        else:hi=t
    return (lo+hi)/2

def parity_case(d,eta,t,phi,L):
    spin=parity(d);p=(1+eta*spin)/(1<<d)
    r=risk_case(d,eta,t,phi,L)
    z=r['results']['coh'];gamma=z['gain']
    uniform=(1+max(0.,gamma)*eta*spin)/(1<<d)
    r['classical']=scores(p,uniform)
    r['match_t']=matching(gamma,d,L)
    for n in z['H2']:assert r['classical']['H2'][n]<=z['H2'][n]+5.e-13
    assert r['classical']['pop_H']<=z['pop_H']+5.e-13
    if r['match_t'] is not None:
        ctrl=population(p,r['match_t'],phi,L)['deph']
        r['match_error']=float(max(abs(uniform-ctrl)))
        assert r['match_error']<5.e-13
    return r

def verify_gauge():
    """For selected orbits compare every orientation against raw circuit logic."""
    from loop_gate.verify import logical
    from loop_gate.build import decode
    rng=np.random.default_rng(99400113)
    total=0;mx=0.;dsm=0.;traces=0
    for g,b,d in [(2,1,4),(2,3,3),(4,2,3),(6,2,2),(8,1,2)]:
        h=g//2;N=h*d
        for L in (1,2,3):
            upper=(1<<b)-1
            low=[0]*g
            for k in range(d):
                for i in range(h):
                    y=int(rng.integers(1,upper+1));x=int(rng.integers(y))
                    low[i]+=x<<(b*k)
                    low[h+(i+k)%h]+=y<<(b*k)
            n=1<<N
            for masks in [[0]*(2*L-1),rng.integers(n,size=2*L-1).tolist()]:
                M=np.zeros((n,n))
                a=.52;u=.4;phi=1.2
                for j in range(n):
                    x=decode(low,b,d,j)
                    vec=np.asarray(logical(x,b,d,a,u,phi,L,masks))
                    M[np.arange(n)^j,j]=abs(vec)**2
                dsm=max(dsm,float(np.max(abs(M.sum(0)-1))),float(np.max(abs(M.sum(1)-1))))
                total+=M.size;traces+=1
                if g==2:
                    angles=[a*exp(-u*((((low[1]>>(k*b))&upper)-((low[0]>>(k*b))&upper))/upper)**2) for k in range(d)]
                    _,_,_,energy=orbit(d,(1<<d)-1)
                    M0=transfer(angles,energy,L,phi,masks)['coh']
                    mx=max(mx,float(np.max(abs(M-M0))))
    assert max(mx,dsm)<3.e-12
    return dict(entries=total,orbits=traces,max_doubly_stochastic_error=dsm,max_orientation_error=mx)

def verify_pair():
    from loop_gate.verify import logical,projector_control
    from loop_gate.build import decode
    rng=np.random.default_rng(99992157)
    mx=0.;n=0
    for d in (2,3,4):
        p=rng.random(1<<d);p/=p.sum()
        for L in (1,2,3):
            phi=.79;angle=.43
            v=population(p,angle,phi,L)
            for mode in ('coh','cut','mid','deph'):
                q=np.zeros_like(p)
                for x,y in product(range(len(p)),repeat=2):
                    args=[(x,y),1,d,angle,0.,phi,L]
                    if mode=='coh':pr=abs(np.asarray(logical(*args)))**2
                    elif d==2:pr=projector_control(*args,mode)
                    else:break
                    for mask,a in enumerate(pr):
                        t,r=decode((x,y),1,d,mask)
                        q[t]+=.5*p[x]*p[y]*a;q[r]+=.5*p[x]*p[y]*a
                if mode=='coh' or d==2:
                    mx=max(mx,float(max(abs(v[mode]-q))));n+=1
    assert mx<1.e-12
    return dict(channels=n,max_error=mx)

def verify_two():
    rng=np.random.default_rng(319011)
    mx=0.;n=0;error=0.
    for L,phi,t in product([1,2,3,6],[.17,pi/4,pi/2,pi,4.72],[.05,.16,.37,.55,.78,1.2]):
        e=np.array([1,0,0,1])
        T=transfer([t,t],e,L,phi)['coh']
        r=float(T[1,0]+T[2,0])
        assert -1.e-12<=r<=.5+1.e-12
        if L==1:mx=max(mx,abs(r-.5*sin(phi/2)**2*sin(4*t)**2))
        for j in range(4):
            change=sum(T[z,j] for z in range(4) if ((z^j).bit_count()&1))
            mx=max(mx,abs(change-r))
        p=rng.random(4);p/=p.sum()
        q=population(p,t,phi,L)['coh']
        prod=np.outer(p.reshape(2,2).sum(1),p.reshape(2,2).sum(0)).ravel()
        deph=population(p,matching(1-r,2,L),phi,L)['deph']
        mx=max(mx,float(max(abs(q-((1-r)*p+r*prod)))),float(max(abs(q-deph))))
        n+=1
    # Brute force finite risk at n=4 for 256 input tuples and all 4 crossover patterns.
    p=np.array([.43,.04,.23,.3]);q=population(p,.55,pi/2,3)['coh']
    r=float(transfer([.55,.55],np.array([1,0,0,1]),3,pi/2)['coh'][[1,2],0].sum())
    actual=0.
    for x in product(range(4),repeat=4):
        for u,v in product([0,1],repeat=2):
            y=list(x)
            for j,z in [(0,u),(2,v)]:
                if z:
                    temp=(y[j]^y[j+1])&1;y[j]^=temp;y[j+1]^=temp
            y=np.bincount(y,minlength=4)/4
            actual+=dist(p,y)**2*np.prod(p[list(x)])*r**(u+v)*(1-r)**(2-u-v)
    error=abs(actual-pair_risk(p,q,4))
    assert max(error,mx)<1e-12
    return dict(cases=n,max_crossover_error=mx,four_row_exact_risk=float(actual),max_risk_error=error)

def study():
    data=dict(gauge=verify_gauge(),pair=verify_pair(),two=verify_two())
    grid=[]
    for args in [(d,.8,t,phi,L) for d in (2,3,4,6) for t,phi in [(.55,pi/2),(.16,pi/2),(.55,pi/4)] for L in (1,2,3)]:
        grid.append(parity_case(*args))
    data['parity']=grid
    return data

def show(data):
    for k in ['gauge','pair','two']:print(k,data[k])
    for v in data['parity']:
        print('d',v['d'],'t',v['t'],'phi/pi',v['phi']/pi,'L',v['L'],'dephased match',v['match_t'])
        for k,r in dict(**v['results'],classical=v['classical']).items():
            print(' ',k,'gain',round(r.get('gain',v['results']['coh']['gain']),8),'H',round(r['pop_H'],9),'E_H2',*[round(a,9) for a in r['H2'].values()])
if __name__=='__main__':
    import contextlib
    target=Path(__file__).with_suffix('.json')
    if '--read' in sys.argv:data=json.loads(target.read_text())
    else:
        data=study()
        if '--save' in sys.argv:
            target.write_text(json.dumps(data,indent=1)+'\n')
            with target.with_suffix('.txt').open('w') as f,contextlib.redirect_stdout(f):show(data)
        else:
            prior=json.loads(target.read_text())
            for new,old in zip(data['parity'],prior['parity'],strict=True):
                for key in new['results']:
                    a=new['results'][key];b=old['results'][key]
                    assert abs(a['pop_H']-b['pop_H'])<1e-10
                    assert max(abs(a['H2'][n]-b['H2'][n]) for n in a['H2'])<1e-10
    show(data)
