"""Weakly broken magnetization. Independent dense and local checks using NumPy."""
import os
for key in ('OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import json,sys
from pathlib import Path
from math import pi
import numpy as np

I=np.eye(2,dtype=complex)
X=np.array([[0,1],[1,0]],complex)
Y=np.array([[0,-1j],[1j,0]])
Z=np.diag([1.,-1.])
T=np.kron(Z,I)+np.kron(I,Z)
B=np.kron(X,X)-np.kron(Y,Y)
BREAK=.5*(np.kron(X,Y)+np.kron(Y,X))
def gate(g,d,e):
    H=.5*g*(np.kron(X,X)+np.kron(Y,Y))+.5*d*np.kron(Z,Z)+e*BREAK
    a,v=np.linalg.eigh(H)
    return (v*np.exp(-1j*a))@v.conj().T
def matrices(theta):
    u,v=theta.T
    return .5*(I+np.cos(v)[:,None,None]*X+(np.sin(u)*np.sin(v))[:,None,None]*Z)
def two_steps(theta,g,d,e,L=2,deph=False):
    """All exact local Z means when L<=2, using disjoint pasts."""
    assert 0<=L<=2
    mats=matrices(theta)
    U=gate(g,d,e)
    for t in range(L):
        if deph:mats*=I
        a=np.arange(t%2,len(mats)-1,2)
        r=np.einsum('nij,nkl->nikjl',mats[a],mats[a+1]).reshape(-1,4,4)
        q=(U@r@U.conj().T).reshape(-1,2,2,2,2)
        mats[a]=np.trace(q,axis1=2,axis2=4)
        mats[a+1]=np.trace(q,axis1=1,axis2=3)
    return (mats[:,0,0]-mats[:,1,1]).real
def act(r,G,i,m):
    """Left multiply the pair i,i+1 in big-endian qubit order."""
    return np.einsum('ab,pbj->paj',G,r.reshape(1<<i,4,-1)).reshape(r.shape)
def dense(theta,g,d,e,L=2,deph=False):
    m=len(theta)
    r=np.ones((1,1))
    for z in matrices(theta):r=np.kron(r,z)
    basis=np.arange(1<<m)
    spin=1-2*((basis[:,None]>>np.arange(m-1,-1,-1))&1)
    M=spin.mean(axis=1);P=spin.prod(axis=1)
    mag0=float(np.diag(r).real@M);par0=float(np.diag(r).real@P)
    U=gate(g,d,e)
    drift=0.;linear=0.;K=0
    for t in range(L):
        if deph:r=np.diag(np.diag(r))
        for i in range(t%2,m-1,2):
            s=float(np.trace(act(r,T,i,m)).real)
            b=float(np.trace(act(r,B,i,m)).real)
            drift+=((np.cos(2*e)-1)*s-np.sin(2*e)*b)/m
            linear+=-2*b/m
            r=act(act(r,U,i,m).conj().T,U,i,m).conj().T
            K+=1
    p=np.diag(r).real
    assert abs(p.sum()-1)<1e-12 and p.min()>-1e-13
    mag=float(p@M);variance=float(p@((M-mag)**2))
    return dict(mag=mag,drift=mag-mag0,var=variance,par_error=abs(float(p@P)-par0),
                relation_error=abs(mag-mag0-drift),K=K,local=spin.T@p,
                # This is the derivative at e=0 only for a trajectory with e=0.
                slope=linear if e==0 else None)
def validate():
    rng=np.random.default_rng(721946)
    worst=dict(pair=0.,drift=0.,parity=0.,deph=0.,slope=0.,local=0.,norm=0.)
    cases=0
    for m in (2,3,5,6,7):
        for L in (1,2,3,4):
            x=rng.uniform(-1.48,1.48,(m,2))
            g,d,e=rng.uniform(-.8,.8,3)
            U=gate(g,d,e)
            diff=U.conj().T@T@U-T
            worst['pair']=max(worst['pair'],float(abs(diff-((np.cos(2*e)-1)*T-np.sin(2*e)*B)).max()))
            worst['norm']=max(worst['norm'],float(abs(np.linalg.norm(diff,2)-4*abs(np.sin(e)))))
            for deph in (False,True):
                z=dense(x,g,d,e,L,deph)
                worst['drift']=max(worst['drift'],z['relation_error'])
                worst['parity']=max(worst['parity'],z['par_error'])
                assert abs(z['drift'])<=4*z['K']*abs(np.sin(e))/m+1e-12
                assert z['var']<=min(1,(2*L+1)/m)+1e-12
                if L<=2:worst['local']=max(worst['local'],float(abs(z['local']-two_steps(x,g,d,e,L,deph)).max()))
                if deph:worst['deph']=max(worst['deph'],float(abs(dense(x,g,d,-e,L,True)['local']-z['local']).max()))
                cases+=1
            ref=dense(x,g,d,0,L)
            def central(h):
                return (dense(x,g,d,h,L)['mag']-dense(x,g,d,-h,L)['mag'])/(2*h)
            ext=(4*central(.0005)-central(.001))/3
            worst['slope']=max(worst['slope'],abs(ext-ref['slope']))
    assert max(worst.values())<1e-9
    return dict(cases=cases,max_errors=worst)
def study():
    db=dict(checks=validate(),response=[],wide=[])
    rng=np.random.default_rng(729911)
    g=.55;d=.74;S=32
    for label,x in [('zero',np.zeros((8,2))),('random',np.arctan(rng.normal(size=(8,2))))]:
        for L in (2,4):
            ref=dense(x,g,d,0,L)
            for e in (.1,.05,.025,.0125):
                plus=dense(x,g,d,e,L);minus=dense(x,g,d,-e,L)
                odd=(plus['mag']-minus['mag'])/2
                sd=(.25*(plus['var']+minus['var'])/S)**.5
                db['response'].append(dict(label=label,L=L,e=e,initial=ref['mag'],mag=plus['mag'],
                    drift=plus['drift'],bound=4*plus['K']*abs(np.sin(e))/len(x),slope=ref['slope'],
                    centered=odd/e,bias=abs(odd/e-ref['slope']),odd=odd,sd32=sd,
                    shots_one_se=int(np.ceil((sd/odd)**2*S))))
    for m in (7,31,127,511,2047,4095):
        x=np.zeros((m,2))
        p=two_steps(x,g,d,.05);q=two_steps(x,g,d,-.05)
        db['wide'].append(dict(m=m,odd=float((p-q).mean()/2),
            bound=4*(m-1)*np.sin(.05)/m,sd_bound=float(np.sqrt(5/(2*m*S)))))
    return db
if __name__=='__main__':
    path=Path(__file__).with_suffix('.json')
    if '--read' in sys.argv:db=json.loads(path.read_text())
    else:
        db=study()
        if '--save' in sys.argv:path.write_text(json.dumps(db,indent=2)+'\n')
        elif path.exists():
            old=json.loads(path.read_text())
            for key in ('response','wide'):
                for a,b in zip(db[key],old[key],strict=True):
                    for k,x in a.items():
                        if isinstance(x,float):assert abs(x-b[k])<1e-9
                        else:assert x==b[k]
    print(db['checks'])
    for r in db['response']:print(r)
    for r in db['wide']:print(r)
