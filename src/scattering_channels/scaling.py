from pathlib import Path
from math import sqrt,log,pi
import numpy as np,json,time
from collections import Counter
from roots import Grid
import channels as ch,paths,circuit,bench,report,truth,check
from scipy.fft import fftn

def triple(r):
    l=r.bit_length();keys=np.arange(1,r+1)
    bit=np.array([[int(j&i).bit_count()%2 for j in keys] for i in range(1<<l)])
    rows=np.tile(bit,(1,3))
    return np.tile(rows,(4,1))
def triplet_check():
    for r in (1,2,4,8,16,32):
        rows=triple(r);t,ops=paths.sparse_fit(rows,4)
        want=[(i,j,pi/4) for i in range(3*r) for j in range(i+1,3*r) if (j-i)%r==0]
        assert t==0 and ops==want
        if r<=4:
            z=ch.coeff(3*r,ops);mask=np.flatnonzero(abs(z)>1.e-12)
            assert len(mask)==2**r and np.allclose(abs(z[mask]),2**(-r/2))
            assert np.array_equal(mask,np.arange(1<<r)*((1<<r)+1))
        if r<=2:
            g=Grid(3*r,2)
            q,info=ch.estimate(g,(rows+.5)/4);bits=check.lab(g)%2
            c=bits[:,:2*r]@(1<<np.arange(2*r))
            m=np.bincount(c,weights=q,minlength=(1<<r)**2).reshape(1<<r,1<<r)
            assert abs(m-np.eye(1<<r)/(1<<r)).max()<1.e-12
        print('triples',r,'d',3*r,'N',len(rows),'active',len(ops),'rank',1<<r,'H=.05 lower',int(np.ceil((1-.1*sqrt(2))*(1<<r))))
def resource(g,n,t,ops,check_it=False):
    gates=Counter()
    for r in range(g.m):
        y=n.reshape(1<<r,2,-1).sum(axis=2)
        keys=np.flatnonzero(y[:,1]>0)
        if r==0:gates['ry']+=len(keys)
        else:
            gates['ry']+=2*len(keys);gates['cx']+=2*len(keys);gates['ccx']+=2*(r-1)*len(keys)
            gates['x']+=2*sum(r-int(z).bit_count() for z in keys)
    kern=circuit.build(g,n,t,ops,True)
    gates.update(u[0] for u in kern)
    gates.update(u[0] for u in circuit.total(g,list(range(g.m,2*g.m)),list(range(g.m)),2*g.m))
    if check_it:
        assert gates==Counter(u[0] for u in circuit.build(g,n,t,ops))
    return dict(gates=sum(gates.values()),kern_gates=len(kern),ccx=gates['ccx'],kernel_qubits=1+max(max(o[2:] if o[0]=='ry' else o[1:]) for o in kern))
def summary(z):
    for k in z[0]['metrics']:
        v=[r['metrics'][k] for r in z]
        print(k,'mean median max',np.mean(v),np.median(v),max(v),flush=True)
def benchmark():
    z=[]
    for (law,n),group in report.groups(report.read()):
        g=Grid(group[0]['d'],group[0]['bits']);W=truth.continuous_weights(law,g)
        for u,row in enumerate(group):
            seed=row['seed'];X=truth.data(law,g,n,seed);counts=g.counts(X)
            t,op=ch.estimate(g,X,info_only=True)
            c=ch.empirical(g,counts)
            def prob(z):return ch.convolve(c,fftn(ch.expand(g,z,t)))
            q=prob(ch.coeff(g.d,op));stats=resource(g,counts,t,op,u==0)
            assert abs(truth.assess(q,W)['H']-row['stats']['full']['H'])<1e-10
            for k in (1,2,3,4):
                vec,b=paths.paths(op,k);p=prob(paths.full(vec,g.d));e=check.h(p,q)
                assert e<=b+1e-10
                stats['bound'+str(k)]=b;stats['simH'+str(k)]=e;stats['risk'+str(k)]=truth.assess(p,W)['H']
            for rounds in (3,9,33):
                y=prob(ch.coeff(g.d,op*rounds));stats['depth'+str(rounds)]=truth.assess(y,W)['H']
            for shots in (4096,65536,1048576):
                p=np.random.default_rng(seed+41).multinomial(shots,q)/shots
                stats['shots'+str(shots)]=truth.assess(p,W)['H']
            assert abs(stats['shots65536']-row['stats']['shots']['H'])<1.e-10
            z.append(dict(seed=seed,metrics=stats))
    Path('stress.json').write_text(json.dumps(z,indent=1))
    summary(z)
def big():
    ans=[]
    for d in (16,32,48):
        for label in ('uniform','chain'):
            rng=np.random.default_rng(130241+d);N=1024
            x=rng.integers(4,size=(N,d))
            if label=='chain':
                x[:,1:]=(x[:,:1]+np.cumsum(rng.choice(4,size=(N,d-1),p=[.45,.25,.05,.25]),axis=1))%4
            start=time.perf_counter()
            t,ops=paths.sparse_fit(x,4)
            t1=time.perf_counter()
            z,b=paths.paths(ops,2)
            t2=time.perf_counter()
            draws=paths.draw(z,t,4,d,16)
            yy=(draws+x[rng.integers(N,size=len(draws))])%4
            t3=time.perf_counter()
            assert yy.shape==(16,d)
            col=Counter(map(tuple,x));a=sum(tuple(v) not in col for v in yy)
            s=dict(pop=label,d=d,N=N,t=t,active=len(ops),action=sum(abs(ang) for _,_,ang in ops),terms=len(z),bound=b,
                   h_base_bound=min(1.,b+sqrt(max(0,1-abs(z.get(0,0.))))),new=int(a),fit_s=t1-start,compile_s=t2-t1,sample16_s=t3-t2)
            print(s,flush=True);ans.append(s)
    Path('big.json').write_text(json.dumps(ans,indent=1))
if __name__=='__main__':triplet_check();benchmark();big()
