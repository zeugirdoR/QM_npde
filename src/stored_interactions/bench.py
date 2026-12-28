"""Independent signed-mode tests on ordinary four-bin observations.
One data split per seed and many unconditional quantum readout trials per split."""
from pathlib import Path
import json,math,time,platform
from functools import lru_cache
import numpy as np
from scipy.stats import t
import adaptive as a
from roots import fwht
d=10;D=1<<(d-1);M=4*D;N=16384
u=np.arange(M);v=((u[:,None]%D)>>np.arange(d-1))&1;phi=u//D
def features(ids):
    return (phi[:,None]-2*v@((ids[:,None]>>np.arange(d-1))&1).T)%4
def truth(s,seed,n=N):
    rng=np.random.default_rng(seed);ids=np.sort(rng.choice(D,s,replace=False))
    z=.4/max(s,1)*np.exp(2j*np.pi*rng.random(s))
    P=a.estimate(features(ids),z)/M
    pick=rng.choice(M,n,p=P)
    x=rng.integers(2,size=(n,d))
    x[:,1:]=2*x[:,1:]+v[pick]
    x[:,0]=(phi[pick]-x[:,1:].sum(1))%4
    assert np.all((x.sum(1)%4)*D+(x[:,1:]%2)@(1<<np.arange(d-1))==pick)
    return (x+rng.random(x.shape))/4,P,ids
def evaluate(P,truth,fit):
    ids,z=fit
    q=a.estimate(features(ids),z)/M
    assert abs(q.sum()-1.)<1.e-11 and min(q)>-1.e-12
    return [a.H(P,q),float(np.array_equal(ids,truth)),int(len(ids))]
def prep(X):
    A=a.signed_summary(X);n=len(X)
    return A,fwht(A)/n,len(A)*np.vdot(A,A).real/n**2
def timings(X,Q,rng):
    times=[[],[],[]];n=len(X);tau=a.threshold(n,D)
    for _ in range(3):
        for k in rng.permutation(3):
            start=time.perf_counter_ns()
            A=a.signed_summary(X)
            if k==2:
                S=len(A)*np.vdot(A,A).real/n**2
                T,c,R=a.budget(S,tau,len(A),n)
            else:
                z=fwht(A)/n
                if k==0:ids,w=a.direct(z,tau)
                if k==1:
                    S=len(A)*np.vdot(A,A).real/n**2
                    idx,T,R=a.proposal(z,S,n,tau,rng)
                    ids,w=a.observed(z,S,idx,R,tau,rng)
                y=a.query(Q,ids,w)
            times[k].append((time.perf_counter_ns()-start)*1.e-6)
    return np.median(times,axis=1).tolist()
def trial(s,seed,reps=24):
    X,P,true=truth(s,seed);n=len(X)
    A,z,S=prep(X);tau=a.threshold(n,D)
    rng=np.random.default_rng(seed+660011);ids,w=a.direct(z,tau)
    raw={'walsh':evaluate(P,true,(ids,w)),'uniform':evaluate(P,true,(np.array([],int),np.array([],complex)))}
    R0=a.budget(S,tau,D,n)[2];res=[]
    for j in range(reps):
        idx,T,R=a.proposal(z,S,n,tau,rng)
        assert R==R0
        got=np.intersect1d(idx,ids)
        res.append([len(idx),int(len(got)==len(ids)),T+2*R*int(len(idx)>0),
          (2*D-4)*T+(4*D-4)*2*R*int(len(idx)>0),
          *evaluate(P,true,a.observed(z,S,idx,R,tau,rng)),
          *evaluate(P,true,a.observed(z,S,idx,8*R,tau,rng)),
          *evaluate(P,true,(got,z[got])),
          *evaluate(P,true,a.direct(a.noise(z,n,rng,alpha=.25,r=0.,eta=.8),tau)),
          *evaluate(P,true,a.direct(a.noise(z,n,rng,alpha=.25,r=.7,eta=.8),tau))])
    Q=rng.random((1024,d));tim=timings(X,Q,rng)
    return dict(seed=seed,s=s,S=float(S),T=T,R=R,raw=raw,values=res,timing=tim)
def interval(dif):
    x=np.array(dif);m=float(x.mean());h=float(x.std(ddof=1)*t.ppf(.975,len(x)-1)/np.sqrt(len(x)))
    return np.array([m,m-h,m+h])
def summary(data):
    print('population, empirical Walsh H, circuit H, high shots H, screen+exact H, oscillator H, squeezed H, P(correct set) Walsh/circuit, shots, CX, CPU ms Walsh/simulator/prep')
    for s in sorted(set(x['s'] for x in data))+['all']:
        r=[x for x in data if s=='all' or x['s']==s]
        val=np.array([np.mean(x['values'],0) for x in r])
        w=np.array([x['raw']['walsh'] for x in r])
        print(s,*np.round(np.r_[w[:,0].mean(),val[:,[4,7,10,13,16]].mean(0),w[:,1].mean(),val[:,5].mean()],7),np.median(val[:,2:4],0),np.round(np.median([x['timing'] for x in r],0),5))
        if s in ('all',4,5,8):
            print('  paired H delta interval',interval(val[:,4]-w[:,0]),'screen covers marks',val[:,1].mean(),'R,T',np.median([[x['R'],x['T']] for x in r],0))
            print('  8x phase delta interval',interval(val[:,7]-w[:,0]))
    print('independent datasets',len(data),'readouts',sum(len(x['values']) for x in data))
if __name__=='__main__':
    import sys
    if '--read' in sys.argv:rows=json.loads(Path('sparse.json').read_text())
    else:
        rows=[trial(s,64158021+1000*s+j) for s in (0,1,2,3,4,5,6,7,8,12) for j in range(32)]
        Path('sparse.json').write_text(json.dumps(rows,separators=(',',':')))
    summary(rows)
