"""Observations to 1,024 queries. Device replies with an instant complete histogram."""
from pathlib import Path
import os,sys,json,time,platform
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
from roots import Grid
import sectors as st, sector_gates as gates, model as m, truth
RATIO=32768
NAMES=('root','blend','simulation','free_compile','host')
def run(g,row,W):
    case,N,seed=row['case'],row['n'],row['seed']
    rng=np.random.default_rng(seed+236061)
    X=truth.data(case,g,N,seed);queries=rng.random((1024,g.d))
    shots=g.M*RATIO
    exact=st.fit(g,X)
    counts=rng.multinomial(shots,exact)
    assert counts.sum()==shots
    for lab,p in [('device',exact),('root',st.classical(g,X,'root')),('blend',st.classical(g,X,'blend'))]:
        assert abs(truth.assess(p,W)['H']-row['res'][lab])<1.e-10
    times={k:[] for k in NAMES}
    programs=[]
    def backend(code,L):
        if code is not None:programs.append(code)
        assert L==shots
        return counts
    def measure(name):
        start=time.perf_counter_ns()
        if name in ('root','blend'):p=st.classical(g,X,kind=name)
        elif name=='simulation':p=st.fit(g,X)
        elif name=='host':p=st.fit(g,X,backend,ratio=RATIO)
        elif name=='free_compile':
            s,b,_,_=st.pilots(g,X);planes=st.learn(g,s,b).planes()
            out=np.asarray(backend(None,shots))
            if out.shape!=(g.M,) or out.dtype.kind not in 'iu' or out.min()<0 or out.sum()!=shots:
                raise ValueError('Incomplete histogram')
            p=out/shots
        values=m.query(g,p,queries)
        elapsed=(time.perf_counter_ns()-start)*1.e-6
        assert len(values)==1024 and min(values)>=0 and abs(p.sum()-1)<1.e-10
        if name in ('host','free_compile'):assert np.array_equal(p,counts/shots)
        elif name=='simulation':assert np.max(abs(p-exact))<1.e-11
        return elapsed
    for i in range(6):
        for lab in rng.permutation(NAMES[:-1]):
            elapsed=measure(lab)
            if i:times[lab].append(elapsed)
    times['host'].append(measure('host'))
    assert len(programs)==1
    inv=gates.gatecounts(programs.pop())
    nops=sum(inv['counts'].values())
    print(case,N,'shots',shots,'wires',inv['wires'],'gates',nops,'ms',
          np.array([np.median(times[k]) for k in NAMES]).round(4),flush=True)
    return dict(case=case,n=N,seed=seed,shots=shots,inventory=inv,wires=inv['wires'],
                gates=nops,work=shots*nops,times=times)
def summary(rows):
    x=np.array([[np.median(r['times'][k]) for k in NAMES] for r in rows])
    print('Methods',NAMES,'median ms',np.median(x,axis=0))
    print('Cases faster than root',np.sum(x<x[:,0,None],axis=0))
    print('Cases faster than blend',np.sum(x<x[:,1,None],axis=0))
    for key in ['shots','wires','gates','work']:
        y=[r[key] for r in rows]
        print(key,'min median max',min(y),np.median(y),max(y))
if __name__=='__main__':
    path=Path('timing.json')
    if '--read' in sys.argv:summary(json.loads(path.read_text()));sys.exit()
    print(platform.platform(),platform.python_version(),'single thread per numerical library')
    print('Records are from fresh.json[:288:24]. Methods in order',NAMES)
    print('One warm-up then five randomly ordered trials per CPU method and free_compile.')
    print('One timed full OpenQASM serialization per case for host. No instruction counting in timing.')
    print('Both host paths receive the same full precomputed multinomial histogram instantly.')
    print('Data generation, sampling, raw decoding, device latency, and numerical integration excluded.',flush=True)
    cases=json.loads(Path('fresh.json').read_text())[:288:24];assert len(cases)==12
    rows=[]
    for name,d,b in truth.CASES:
        g=Grid(d,b);W=truth.continuous_weights(name,g)
        for row in cases:
            if row['case']==name:rows.append(run(g,row,W))
    assert [r['seed'] for r in rows]==[r['seed'] for r in cases]
    summary(rows)
    if '--save' in sys.argv:path.write_text(json.dumps(rows,separators=(',',':')))
    else:
        orig=json.loads(path.read_text());assert len(orig)==len(rows)
        for x,y in zip(orig,rows):
            assert all(x[k]==y[k] for k in ['case','seed','n','shots','wires','inventory','gates','work'])
