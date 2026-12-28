"""Uniform local risk, balanced passes and exact conditional averaging.
Only the 3-bit four-row diagnostic uses the enumerated table in this module."""
from collective import *
from scipy.linalg import hadamard
from collections import defaultdict
def exact_law(grid,s):
    D=grid.M;g=s.g;M=D**g;z=np.arange(M)
    X=(z[:,None]>>(grid.m*np.arange(g)))%D
    key=sum((((X>>j)&1).sum(1))*(g+1)**j for j in range(grid.m))
    T=np.zeros((M,D));N=np.zeros((M,D));err=0.;total=0
    for j in range(g):N[z,X[:,j]]+=1/g
    for q in np.unique(key):
        rows=np.flatnonzero(key==q);n=len(rows)
        v=X[rows];total+=n*n
        P=run(grid,s,np.repeat(v,n,axis=0),forced=np.tile(v,(n,1))).reshape(n,n)
        err=max(err,np.max(abs(P.sum(0)-1)),np.max(abs(P.sum(1)-1)))
        T[rows]=P@N[rows]
    print('Sector checks',g,total,err)
    assert err<1.e-12 and abs(T.sum(1)-1).max()<1.e-12
    return T,N
def deriv(g,D,T,N):
    F=hadamard(D).astype(float)[:,1:];h=D-1
    R=(T@F).T@(N@F)*g/len(N)
    assert np.linalg.norm(R,2)<1+1e-12
    v=np.flatnonzero(np.array([int(i).bit_count()==1 for i in range(1,D)]))
    assert abs(R[v]-np.eye(h)[v]).max()<1e-12
    return R
def mc(grid,s,T,N,R,n,epochs,count,seed,beta):
    # One pass is a random ordering of the *entire* sample.
    rng=np.random.default_rng(seed);h=grid.M-1;D=grid.M;g=s.g
    F=hadamard(D).astype(float)[:,1:]
    Z=rng.normal(size=(count,h));Z*=np.sqrt(h)/np.linalg.norm(Z,axis=1)[:,None]
    truth=(1+Z@F.T/np.sqrt(n))/D
    P=np.empty_like(truth)
    ans=defaultdict(list)
    for start in range(0,count,32):
        H=min(count-start,32)
        prob=truth[start:start+H];C=prob.cumsum(1);C[:,-1]=1
        X=np.array([np.searchsorted(p,rng.random(n)) for p in C],np.int32)
        emp=np.stack([np.bincount(x,minlength=D) for x in X])/n
        P[start:start+H]=emp
        for kind in ['iid','balanced']:
            if kind=='iid':words=X[np.arange(H)[:,None],rng.integers(n,size=(H,n*epochs))]
            else:words=np.concatenate([rng.permuted(X,axis=1) for _ in range(epochs)],axis=1)
            words=words.reshape(-1,g)
            idx=words@(1<<(grid.m*np.arange(g)))
            y=run(grid,s,words,int(rng.integers(2**50)))
            z=y@(1<<(grid.m*np.arange(g)))
            for k,q in [('exact',T[idx]),('counts',N[z])]:
                active=q.reshape(H,-1,D).mean(1)
                est=blend(emp,active,beta)
                ans[kind+'_'+k].append(est)
    A=(1-beta)*np.eye(h)+beta*R
    base=float(np.sum((A-np.eye(h))**2)+np.sum(A**2))
    residual_exact=float(g*np.sum((T@F)**2)/len(T))
    sq=float(np.sum(R**2))
    pred={kind+'_'+k:base+beta**2/epochs*(v-(sq if kind=='balanced' else 0)) for kind in ['iid','balanced'] for k,v in [('exact',residual_exact),('counts',h)]}
    pred['hist']=h;pred['scalar']=h/2
    ans['hist']=[P];ans['scalar']=[blend(P,np.ones_like(P)/D,.5)]
    data={}
    for k,items in ans.items():
        Q=np.vstack(items)
        assert abs(Q.sum(1)-1).max()<1e-12
        e=np.linalg.norm(np.sqrt(Q)-np.sqrt(truth),axis=1)/np.sqrt(2)
        v=8*n*e**2
        data[k]=dict(pred=pred[k],observed=float(v.mean()),se=float(v.std(ddof=1)/np.sqrt(count)),meanH=float(e.mean()))
    return dict(n=n,epochs=epochs,lambda_active=beta,replicates=count,R2=sq,exact_second=residual_exact,signal_noise=base,results=data)
def study():
    grid=Grid(3,1);results=[]
    for g in (2,4):
        s=Rule('half',g,.65,0.)
        T,N=exact_law(grid,s);R=deriv(g,grid.M,T,N)
        for n,e,beta in [(256,1,.7),(4096,1,.7),(4096,4,.7),(4096,1,1.)]:
            u=mc(grid,s,T,N,R,n,e,1024,872011039+n+e*8192+g,beta)
            results.append(dict(g=g,rule=asdict(s),R=R.tolist(),**u))
    return results
def show(data):
    for r in data:
        print('g,n,e,weight,R2,conditional second,base',*[round(r[k],7) for k in ['g','n','epochs','lambda_active','R2','exact_second','signal_noise']])
        for k,q in r['results'].items():print(k,*[round(v,8) for v in q.values()])
if __name__=='__main__':
    f=Path('grp_risk.json')
    db=json.loads(f.read_text()) if '--read' in sys.argv else study();show(db)
    if '--save' in sys.argv:f.write_text(json.dumps(db,indent=1))
    else:
        for a,b in zip(db,json.loads(f.read_text()),strict=True):
            for k,r in a['results'].items():assert max(abs(v-b['results'][k][q]) for q,v in r.items())<1e-7
