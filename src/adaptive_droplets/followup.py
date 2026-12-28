"""Independent threshold sensitivity and resource tests, including a matched optical energy control."""
from pathlib import Path
import numpy as np,json,time,math
import adaptive as a,bench,chip
from roots import fwht

def run(s,seed,reps=16):
    X,P,true=bench.truth(s,seed)
    A,z,S=bench.prep(X);D=len(A);n=len(X);tau=a.threshold(n,D)
    loose=math.sqrt(2*math.log(D)/n)
    rng=np.random.default_rng(seed+314576)
    direct=bench.evaluate(P,true,a.direct(z,tau))
    alt=bench.evaluate(P,true,a.direct(z,loose))
    data=[]
    # Compare optical displacements at equal conditional stored energy before loss.
    r=.7;eta=.8;alpha=.25
    E=alpha**2*np.vdot(A,A).real+2*D*math.sinh(r)**2
    alphaeq=math.sqrt(E/np.vdot(A,A).real)
    for _ in range(reps):
        out=[]
        for t in [tau,loose]:
            ids,T,R=a.proposal(z,S,n,t,rng)
            model=a.observed(z,S,ids,R,t,rng)
            out.extend(bench.evaluate(P,true,model));out.append(T+2*R*int(len(ids)>0))
        for strength,sq in [(alpha,r),(alphaeq,0.)]:
            t=a.noise(z,n,rng,strength,sq,eta)
            out.extend(bench.evaluate(P,true,a.direct(t,tau)))
        data.append(out)
    return dict(seed=seed,s=s,S=float(S),base=direct,alt=alt,ret=data,E=E)
def summary(rows):
    for s in [0,4,5,6,7,8,12]:
        r=[x for x in rows if x['s']==s]
        a0=np.array([x['base'][0] for x in r]);a1=np.array([x['alt'][0] for x in r])
        v=np.array([np.mean(x['ret'],0) for x in r]);p=v[:,0];q=v[:,4]
        print('s',s,'n',len(r),'H Walsh/circuit, relaxed Walsh/circuit, squeezed/equal-energy unsqueezed',
            np.round([a0.mean(),p.mean(),a1.mean(),q.mean(),v[:,8].mean(),v[:,11].mean()],7))
        if s==8:
            print('strict paired',bench.interval(p-a0),'relaxed paired',bench.interval(q-a1))
            print('shots strict/relaxed',v[:,3].mean(),v[:,7].mean())
def cost():
    print('d A nnz, S, T, R, all CX given a nonempty screen, CPU Walsh+1024 queries ms')
    for d in [6,10,14,18,20]:
        rng=np.random.default_rng(450880+d);n=1024;D=1<<(d-1)
        h=a.direction(np.array([int(rng.integers(D))]),d)[0]
        x=rng.integers(4,size=(n,d));v=rng.choice(4,n,p=[.45,.25,.05,.25])
        x[:,0]=(v-x[:,1:]@h[1:])%4
        X=(x+rng.random(x.shape))/4;Q=rng.random((1024,d));tau=a.threshold(n,D)
        el=[]
        for _ in range(5):
            start=time.perf_counter_ns();A=a.signed_summary(X);z=fwht(A)/n;ids,w=a.direct(z,tau)
            y=a.query(Q,ids,w)
            el.append(1.e-6*(time.perf_counter_ns()-start))
        S=D*np.vdot(A,A).real/n**2
        T,c,R=a.budget(S,tau,D,n);L=(2*D-4)*T+2*R*(4*D-4)
        print(d,np.count_nonzero(A),round(S,7),T,R,L,round(np.median(el),5))
if __name__=='__main__':
    import sys
    if '--read' in sys.argv:r=json.loads(Path('sensitivity.json').read_text())
    else:
        r=[run(s,763124502+1000*s+j) for s in [0,4,5,6,7,8,12] for j in range(32)]
        Path('sensitivity.json').write_text(json.dumps(r,separators=(',',':')))
    summary(r)
    cost()
