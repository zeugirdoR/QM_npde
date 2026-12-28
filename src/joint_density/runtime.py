"""Raw observations through deployment queries, zero device latency for circuit timings."""
from pathlib import Path
import time,json,sys,platform
import numpy as np
import routed,router_gates as gates,fast_ab,fast_control,truth,controller as c
from roots import Grid

def payload(g,s,mode,seed):
    T=routed.joint(g,s,mode,return_state=True)
    rng=np.random.default_rng(seed+306112)
    p=abs(T.ravel())**2
    if mode=='AB':
        q=fast_ab.law(g,s,mode)
        assert max(abs(q-routed.decode(g,T)))<1.e-11
    np.cumsum(p,out=p)
    u=np.searchsorted(p,rng.random(16*g.M)*p[-1],side='right')
    return (u//g.M)+g.M*(u%g.M)

def trial(g,law,N,seed):
    X=truth.data(law,g,N,seed);s=np.sqrt(routed.pilot(g.counts(X)))
    Q=np.random.default_rng(seed+45).random((1024,g.d))
    modes=['AB','wide']
    shots=16*g.M;count={};words={};truthp={}
    for mode in modes:
        words[mode]=payload(g,s,mode,seed)
        truthp[mode]=c.histogram(g,words[mode],shots)
        code=gates.compile(g,s,mode,True);inv=gates.gatecounts(code)
        count[mode]=dict(inv,work=sum(inv['counts'].values())*shots)
    def cpu_ab():return fast_ab.law(g,np.sqrt(routed.pilot(g.counts(X))),'AB',True)
    tests=['selector','pilot','cpu_ab','AB','wide','decode_only']
    times={k:[] for k in tests};rng=np.random.default_rng(seed+193)
    for i in range(6):
        for key in rng.permutation(tests):
            t=time.perf_counter_ns()
            if key=='selector':p=fast_control.fit(g,X)
            elif key=='pilot':p=routed.pilot(g.counts(X))
            elif key=='cpu_ab':p=cpu_ab()
            elif key=='decode_only':p=c.histogram(g,words['wide'],shots)
            else:p=c.fit(g,X,lambda code,n:words[key],key,shots)
            x=c.query(g,p,Q)
            dt=(time.perf_counter_ns()-t)*1.e-6
            if key in modes:assert np.array_equal(p,truthp[key])
            assert abs(p.sum()-1)<1.e-9 and min(x)>=0
            if i:times[key].append(dt)
    print(law,N,shots,'ms',np.round([np.median(v) for v in times.values()],4),flush=True)
    return dict(case=law,n=N,seed=seed,shots=shots,count=count,times=times)

def summary(rows):
    ms=np.array([[np.median(x) for x in r['times'].values()] for r in rows])
    print('order',list(rows[0]['times']))
    print('medians across 12 cases',np.median(ms,0))
    print('host faster than selector',np.sum(ms[:,3:5]<ms[:,0,None],0))
    for mode in ('AB','wide'):
        print(mode,'median logical gates',np.median([r['count'][mode]['work'] for r in rows]),'median shots',np.median([r['shots'] for r in rows]))
    print('median ns per shot for free-host break even',np.median(ms[:,0]*1e6/[r['shots'] for r in rows]))
if __name__=='__main__':
    path=Path('runtime.json')
    if '--read' in sys.argv:summary(json.loads(path.read_text()));sys.exit()
    routed.lib=routed.build()
    print(platform.platform(),platform.python_version())
    rows=[trial(Grid(d,b),law,N,1732350103+100000*l+N) for l,(law,d,b) in enumerate(truth.CASES) for N in truth.SIZES]
    if '--save' in sys.argv:path.write_text(json.dumps(rows,separators=(',',':')))
    else:
        prev=json.loads(path.read_text());assert len(prev)==len(rows)
        for x,y in zip(prev,rows):assert all(x[k]==y[k] for k in ('case','n','seed','shots','count'))
    summary(rows)
