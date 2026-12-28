"""Grid learning from raw rows. Pass a hardware backend into fit() for new deployments.
Time host work assuming the instrument returns every histogram instantaneously."""
from pathlib import Path
import time,sys,json,platform
import numpy as np
from roots import Grid
import adaptive as a,general,truth,fast_control,circuits,dynamics,wide,device

def fit(g,X,mode,backend):
    N=len(X);D=g.M;A=g.counts(X)/N-1./D
    S=float(D*np.dot(A,A));tau=np.sqrt(np.log(D)/N)
    T,c,R=a.budget(S,tau,D,N)
    if not T:return np.full(D,1/D)
    def ask(code,shots,m):
        h=np.asarray(backend(code,shots))
        assert len(h)==m and np.min(h)>=0 and np.all(h==np.floor(h)) and h.sum()==shots
        return h
    ids=a.screen(ask(circuits.compile(A,mode,g=g),T,D),c,general.conjugates(g)[1])
    if not len(ids):return np.full(D,1/D)
    u=np.zeros(len(ids),complex)
    for j in range(2):
        p=circuits.compile(A,mode,ids,j*np.pi/2,g=g)
        h=ask(p,R,2*D)
        u+=1j**j*np.sqrt(len(ids)*S)*(h[ids]-h[ids+D])/R
    keep=abs(u)>=tau
    return general.full(g,ids[keep],u[keep])
def reference(g,X):
    z=general.spectrum(g,g.counts(X)/len(X));z[0]=0
    return general.full(g,*a.direct(z,np.sqrt(np.log(g.M)/len(X)),general.conjugates(g)[1]))
def payload(g,X,mode,seed):
    rng=np.random.default_rng(seed+751873)
    N=len(X);D=g.M;z=general.spectrum(g,g.counts(X)/N);z[0]=0
    S=np.vdot(z,z).real;tau=np.sqrt(np.log(D)/N)
    center=g.counts(X)/N-1./D
    T,c,R=a.budget(float(D*np.dot(center,center)),tau,D,N)
    q,u=wide.dense(z/np.sqrt(S),mode)
    h=[rng.multinomial(T,q)];ids=a.screen(h[0],c,general.conjugates(g)[1])
    if len(ids):
        for j in range(2):
            p=dynamics.phase_law(q,u,1,ids,j*np.pi/2).ravel().clip(min=0.)
            h.append(rng.multinomial(R,p/p.sum()))
    return h
def trial(g,case,N,seed,mode):
    X=truth.data(case,g,N,seed);rng=np.random.default_rng(seed+812)
    Q=rng.random((1024,g.d))
    hist=payload(g,X,mode,seed)
    jobs=[]
    def backend(code,r):
        j=len(jobs);jobs.append((code,r));return hist[j]
    times=[[],[],[]]
    for k in range(6):
        for j in rng.permutation(3):
            jobs.clear()
            start=time.perf_counter_ns()
            if j==0:p=fast_control.fit(g,X)
            elif j==1:p=reference(g,X)
            else:p=fit(g,X,mode,backend)
            value=g.M*p[g.labels(Q)]
            dt=(time.perf_counter_ns()-start)*1.e-6
            assert min(value)>=0 and abs(sum(p)-1)<2.e-10
            if k>0:times[j].append(dt)
    jobs.clear();p=fit(g,X,mode,backend)
    inventory=[dict(shots=r,**circuits.gatecounts(code)) for code,r in jobs]
    assert len(inventory)==len(hist)
    shots=sum(r['shots'] for r in inventory)
    gates=sum(r['shots']*sum(r['counts'].values()) for r in inventory)
    print(mode,case,N,'shots',shots,'gates',gates,'CPU ms',np.round(np.median(times,1),4),flush=True)
    return dict(seed=seed,case=case,n=N,mode=mode,times=times,shots=shots,gates=gates,jobs=inventory)
def summary(rows):
    for mode in ['AB','wide']:
        s=[r for r in rows if r['mode']==mode]
        ms=np.array([np.median(r['times'],axis=1) for r in s])
        shots=np.array([r['shots'] for r in s])
        print(mode,'selector / exact uncoupled / QASM ms',np.median(ms,axis=0),
              'median shots',np.median(shots),'gates',np.median([r['gates'] for r in s]),
              'selector time per shot ns median',np.median(ms[:,0]*1.e6/shots),
              'host faster',np.sum(ms[:,0]>ms[:,2]),flush=True)
if __name__=='__main__':
    path=Path('grid_time.json')
    if '--read' in sys.argv:summary(json.loads(path.read_text()));sys.exit(0)
    wide.kernel=wide.setup()
    print(platform.platform(),platform.python_version())
    rng=np.random.default_rng(6554)
    def test(code,r):
        p,_=device.simulate(code)
        return rng.multinomial(r,p/p.sum())
    g=Grid(2,2);X=truth.data('curve',g,4096,8899)
    for mode in ('AB','wide'):
        p=fit(g,X,mode,test);assert min(p)>=0 and abs(sum(p)-1)<1.e-10
        print('small grid end-to-end via gate simulator',mode,'normalized',sum(p))
    rows=[]
    for l,(case,d,b) in enumerate(truth.CASES):
        for N in truth.SIZES:
            for mode in ('AB','wide'):
                rows.append(trial(Grid(d,b),case,N,1732350103+100000*l+N,mode))
    if '--save' in sys.argv:path.write_text(json.dumps(rows,separators=(',',':')))
    else:
        saved=json.loads(path.read_text())
        for x,y in zip(rows,saved):
            assert all(x[k]==y[k] for k in ['case','seed','n','mode','shots','gates','jobs'])
    summary(rows)
