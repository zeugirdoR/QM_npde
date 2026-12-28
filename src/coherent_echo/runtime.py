"""Elapsed host time from observations to 1,024 lookups. The backend has zero latency."""
from pathlib import Path
import time,json,sys,platform
import numpy as np
import routed,echo_gates as gates,protected,fast_control,truth,controller as c,wide_echo
from roots import Grid

def payload(g,s,mode,seed):
    T=wide_echo.position(g,s,mode)
    rng=np.random.default_rng(seed+306112);out={}
    for reflect in (False,True):
        if reflect:routed.reflect(T,s)
        wide_echo.route(T,s)
        if mode=='AB':
            q=protected.law(g,s,mode,reflect=reflect)
            assert max(abs(q-routed.decode(g,T)))<1.e-11
        p=abs(T.ravel())**2;np.cumsum(p,out=p)
        u=np.searchsorted(p,rng.random(16*g.M)*p[-1],side='right')
        out[reflect]=(u//g.M)+g.M*(u%g.M)
        if not reflect:wide_echo.route(T,s)
    return out

def trial(g,law,N,seed):
    X=truth.data(law,g,N,seed);s=np.sqrt(routed.pilot(g.counts(X)))
    Q=np.random.default_rng(seed+45).random((1024,g.d))
    configs={'AB':('AB',True,False),'wide':('wide',True,False),
             'shrink':('AB',False,False),'literal':('AB',True,True)}
    shots=16*g.M;count={};truthp={};words={}
    source={k:payload(g,s,k,seed) for k in ('AB','wide')}
    for k,(mode,ref,literal) in configs.items():
        words[k]=source[mode][ref]
        truthp[k]=c.histogram(g,words[k],shots)
        code=gates.compile(g,s,mode,reflect=ref,literal=literal);inv=gates.gatecounts(code)
        count[k]=dict(inv,work=sum(inv['counts'].values())*shots)
    def cpu_ab():return protected.law(g,np.sqrt(routed.pilot(g.counts(X))),'AB',reflect=True)
    tests=['selector','pilot','cpu_ab',*configs,'decode_only']
    times={k:[] for k in tests};rng=np.random.default_rng(seed+193)
    for i in range(6):
        for key in rng.permutation(tests):
            t=time.perf_counter_ns()
            if key=='selector':p=fast_control.fit(g,X)
            elif key=='pilot':p=routed.pilot(g.counts(X))
            elif key=='cpu_ab':p=cpu_ab()
            elif key=='decode_only':p=c.histogram(g,words['wide'],shots)
            else:
                mode,ref,literal=configs[key]
                p=c.fit(g,X,lambda code,n:words[key],mode,shots,ref,literal)
            x=c.query(g,p,Q)
            dt=(time.perf_counter_ns()-t)*1.e-6
            if key in configs:assert np.array_equal(p,truthp[key])
            assert abs(p.sum()-1)<1.e-9 and min(x)>=0
            if i:times[key].append(dt)
    print(law,N,shots,'ms',np.round([np.median(v) for v in times.values()],4),flush=True)
    return dict(case=law,n=N,seed=seed,shots=shots,count=count,times=times)

def summary(rows):
    ms=np.array([[np.median(x) for x in r['times'].values()] for r in rows])
    print('order',list(rows[0]['times']))
    print('medians across 12 cases',np.median(ms,0))
    print('host faster than selector',np.sum(ms[:,3:7]<ms[:,0,None],0))
    for mode in rows[0]['count']:
        print(mode,'median logical gates',np.median([r['count'][mode]['work'] for r in rows]),'median shots',np.median([r['shots'] for r in rows]))
if __name__=='__main__':
    path=Path('runtime.json')
    if '--read' in sys.argv:summary(json.loads(path.read_text()));sys.exit()
    wide_echo.setup()
    print(platform.platform(),platform.python_version())
    rows=[trial(Grid(d,b),law,N,1732350103+100000*l+N) for l,(law,d,b) in enumerate(truth.CASES) for N in truth.SIZES]
    if '--save' in sys.argv:path.write_text(json.dumps(rows,separators=(',',':')))
    else:
        prev=json.loads(path.read_text());assert len(prev)==len(rows)
        for x,y in zip(prev,rows):assert all(x[k]==y[k] for k in ('case','n','seed','shots','count'))
    summary(rows)
