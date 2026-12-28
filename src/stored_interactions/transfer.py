"""True phase-sensitive pair transfer. Nonlinear two-copy response with an O(D) exact shortcut."""
import numpy as np,math,json
from pathlib import Path
import dynamics as dy,adaptive as a,study,bench,truth,general
from roots import Grid
def turn(y):
    u=y.reshape(-1,2);return np.stack([u[:,0]+u[:,1],u[:,1]-u[:,0]],1).ravel()/np.sqrt(2)
def compressed(v,L,rev=False,full=False):
    # M=x v^T+v x^T + diag(h). The transpose here is not a conjugate transpose.
    x=v/2;h=np.zeros_like(x);p=abs(v)**2
    for _ in range(L):
        if not rev:
            d=2*x*v+h;h=h+turn(d)-d
        u=h*v.conj()
        x=-x+2*v*np.vdot(v,x)-2*u+2*v*np.vdot(v,u)
        if rev:
            d=2*x*v+h;h=h+turn(d)-d
    q=abs(x)**2+p*np.vdot(x,x).real+2*(x*v.conj()*np.vdot(x,v)).real+abs(h)**2+4*((x*v).conj()*h).real
    z=x+v*np.vdot(v,x)+h*v.conj()
    assert min(q)>-1.e-10 and abs(q.sum()-1)<1.e-9 and np.max(abs(z)**2-q)<1.e-10
    q=q.clip(min=0.);q/=q.sum()
    return (q,z,x,h) if full else (q,z)
def explicit(v,L,rev=False):
    M=np.outer(v,v);R=np.eye(len(v))-2*np.outer(v,v.conj())
    for _ in range(L):
        if not rev:np.fill_diagonal(M,turn(np.diag(M).copy()))
        M=R@M@R.T
        if rev:np.fill_diagonal(M,turn(np.diag(M).copy()))
    return (abs(M)**2).sum(1),M@v.conj(),M
def stats(z,S,n,tau,sc,seed,valid=None,reps=8):
    out={}
    for key,L,rev in [('transfer',1,False),('transfer3',3,False),('back',1,True)]:
        q,y=compressed(z/np.sqrt(S),L,rev);y*=np.sqrt(S)
        ideal=sc(*a.direct(y,tau,valid))
        rng=np.random.default_rng(seed);samples=[]
        for _ in range(reps):
            ids,x,T,R,cc=dy.get(q,y,S,n,tau,rng,valid)
            samples.append([sc(ids,x),len(ids),T,R])
        out[key]=dict(ideal=ideal,shots=samples,tv=float(.5*abs(q-abs(z)**2/S).sum()))
    return out
def one(case,seed):
    X,P,_=study.data(case,seed)
    A,z,S=bench.prep(X)
    def sc(ids,x):return study.evaluate(P,(ids,x))
    return dict(seed=seed,case=case,results=stats(z,S,study.n,math.sqrt(2*np.log(study.D)/study.n),sc,seed+8101000))
def grid(g,W,r):
    law,seed,n=r['law'],r['seed'],r['N']
    X=truth.data(law,g,n,seed);z=general.spectrum(g,g.counts(X)/n);z[0]=0.
    S=float(np.vdot(z,z).real)
    def sc(ids,x):return truth.assess(general.full(g,ids,x),W)['H']
    return dict(seed=seed,law=law,results=stats(z,S,n,math.sqrt(math.log(g.M)/n),sc,seed+921772,general.conjugates(g)[1],4))
def run(read):
    for m in [2,4,6,8]:
        for L in (1,3,5):
            rng=np.random.default_rng(4692+m+L)
            for rev in (True,False):
                v=rng.normal(size=1<<m)+1j*rng.normal(size=1<<m);v[0]=0;v/=np.linalg.norm(v)
                q,y,x,h=compressed(v,L,rev,True);a1,b,M=explicit(v,L,rev)
                assert np.max(abs(np.outer(x,v)+np.outer(v,x)+np.diag(h)-M))<1e-11
                assert np.allclose(q,a1,atol=1e-12) and np.allclose(y,b,atol=1e-12)
    for phi in (0,np.pi/2):
        v=np.array([1.,np.exp(1j*phi)])/np.sqrt(2)
        print('phase',phi,'output',compressed(v,1),flush=True)
    for key in ['signed','grid']:
        base=json.loads(Path(key+'.json').read_text());dest=Path('transfer_'+key+'.json')
        if read:new=json.loads(dest.read_text())
        else:
            if key=='signed':new=[one(r['case'],r['seed']) for r in base]
            else:
                new=[]
                for l,dim,bits in truth.CASES:
                    g=Grid(dim,bits);W=truth.continuous_weights(l,g)
                    new.extend(grid(g,W,r) for r in base if r['law']==l)
            dest.write_text(json.dumps(new,separators=(',',':')))
        for j,h in zip(base,new):
            assert j['seed']==h['seed']
            h['results']['base']=j['results']['base']
        print('transfer, transfer3, back, baseline')
        field='case' if key=='signed' else 'law'
        for k in list(dict.fromkeys(i[field] for i in new))+['ALL']:
            u=[i for i in new if k=='ALL' or k==i[field]]
            print(k,'ideal',np.round([study.values(u,x,'ideal').mean() for x in u[0]['results']],6),'sample',np.round([study.values(u,x).mean() for x in u[0]['results']],6))
        print('paired delta vs base',bench.interval(study.values(new,'transfer')-study.values(new,'base')),flush=True)
if __name__=='__main__':
    import sys
    run('--read' in sys.argv)
