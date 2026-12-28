"""Both noncommuting pulses are two-memory interactions. Control for the local reflections."""
import json,sys
import numpy as np
from pathlib import Path
import transfer,study,pairchip,device,dynamics as dy,adaptive as a,bench,general,truth
from roots import Grid,fwht
def interaction(z,order):
    D=np.where(np.arange(len(z))%2==0,-1j,1.)
    return transfer.turn(D*z) if order=='detune_turn' else D*transfer.turn(z)
def evolve(v,order,L=1,full=False):
    x=v/2;h=0*v
    for _ in range(L):
        d=2*x*v+h;h+=interaction(d,order)-d
        u=h*v.conj();x=-x+2*v*np.vdot(v,x)-2*u+2*v*np.vdot(v,u)
    q=abs(x)**2+abs(v)**2*np.vdot(x,x).real+2*(x*v.conj()*np.vdot(x,v)).real+abs(h)**2+4*((x*v).conj()*h).real
    g=x+v*np.vdot(v,x)+h*v.conj()
    assert abs(q.sum()-1.)<1e-10 and min(q)>-1e-10 and max(abs(g)**2-q)<1e-10
    q=q.clip(min=0);q/=sum(q)
    if full:return q,g,np.outer(x,v)+np.outer(v,x)+np.diag(h)
    return q,g
def gates(save):
    folder=Path('demo');rng=np.random.default_rng(20109)
    records=[]
    for label,A,L in [('real',np.array([2,0],complex),1),('imag',np.array([1+1j,1-1j]),1),
                      ('many',rng.normal(size=8)+1j*rng.normal(size=8),3)]:
        v=fwht(A)/np.linalg.norm(A)/np.sqrt(len(A));D=len(A)
        for order in ['detune_turn','turn_detune']:
            q,g,M=evolve(v,order,L,True)
            R=np.eye(D)-2*np.outer(v,v.conj());X=np.outer(v,v)
            for _ in range(L):
                np.fill_diagonal(X,interaction(np.diag(X),order));X=R@X@R.T
            assert np.max(abs(X-M))<1e-11
            jobs=[];ids=np.array([0,D-1])
            for j,t in enumerate([None,0.,np.pi/2]):
                name=order+'_'+label+['_discovery','_real','_imag'][j]
                code=pairchip.compile_pair(A,order,L,ids=ids if j else None,theta=t)
                f=folder/(name+'.qasm')
                if save:f.write_text(code)
                assert f.read_text()==code
                p,vec=device.simulate(code)
                ideal=q if j==0 else dy.phase_law(q,g,1.,ids,t).ravel()
                e=float(max(abs(p-ideal)));assert e<1e-10
                jobs.append(dict(name=name,prob=p.tolist(),error=e,**pairchip.gatecounts(code)))
            records.append(dict(A=np.c_[A.real,A.imag].tolist(),L=L,order=order,ids=ids.tolist(),jobs=jobs))
            print(label,order,'q0',q[0],'max error',max(j['error'] for j in jobs),flush=True)
    if save:(folder/'two_body.json').write_text(json.dumps(records,indent=1))
def evaluate(z,S,tau,n,score,seed,valid=None,reps=8):
    v=z/np.sqrt(S);out={};Q=[]
    for order in ['detune_turn','turn_detune']:
        q,g=evolve(v,order);y=g*np.sqrt(S);Q.append(q)
        rng=np.random.default_rng(seed)
        r=[]
        for _ in range(reps):
            idx,w,T,R,k=dy.get(q,y,S,n,tau,rng,valid)
            r.append([score(idx,w),len(idx),T,R])
        out[order]=dict(ideal=score(*a.direct(y,tau,valid)),shots=r)
    return out,float(abs(Q[0]-Q[1]).sum()/2)
def fit(z,ix=None,weights=None):
    seed=z['seed']
    if 'case' in z:
        X,P,_=study.data(z['case'],seed);A,w,S=bench.prep(X)
        def sc(i,x):return study.evaluate(P,(i,x))
        r,t=evaluate(w,S,np.sqrt(2*np.log(study.D)/study.n),study.n,sc,seed+8101000)
    else:
        n=z['N'];X=truth.data(z['law'],ix,n,seed)
        w=general.spectrum(ix,ix.counts(X)/n);w[0]=0;S=np.vdot(w,w).real
        def sc(i,x):return truth.assess(general.full(ix,i,x),weights)['H']
        r,t=evaluate(w,S,np.sqrt(np.log(ix.M)/n),n,sc,seed+921772,general.conjugates(ix)[1],4)
    return dict(seed=seed,results=r,tv=t)
def run(save):
    gates(save)
    for fname in ('signed','grid'):
        base=json.loads(Path(fname+'.json').read_text());dest=Path('both_'+fname+'.json')
        if fname=='signed':r=[fit(b) for b in base]
        else:
            r=[]
            for law,d,bits in truth.CASES:
                g=Grid(d,bits);W=truth.continuous_weights(law,g)
                r.extend(fit(b,g,W) for b in base if b['law']==law)
        if save:dest.write_text(json.dumps(r,separators=(',',':')))
        else:
            saved=json.loads(dest.read_text())
            for x,y in zip(r,saved):
                assert x['seed']==y['seed']
                for k in x['results']:
                    assert np.allclose(x['results'][k]['shots'],y['results'][k]['shots'],rtol=0,atol=1e-11)
        assert all(x['seed']==y['seed'] for x,y in zip(r,base))
        print(fname,len(r),'mean TV of order change',np.mean([x['tv'] for x in r]),flush=True)
        for k in r[0]['results']:
            v=study.values(r,k);b=study.values(base,'base')
            print(k,'H ideal, readout, paired vs uncoupled',study.values(r,k,'ideal').mean(),v.mean(),bench.interval(v-b),flush=True)
if __name__=='__main__':run('--save' in sys.argv)
