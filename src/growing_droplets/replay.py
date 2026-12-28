"""Use the same learned circuits for capped, unbounded and direct simulation."""
import json,time
from pathlib import Path
import numpy as np
import analyze,local,truth
from roots import Grid
from matrix.mps import simulate,evolve,sample
CAPS=(2,4,8,16,32,None)
def simulate_one(r,arrays,W):
    g=Grid(r['d'],r['bits'])
    seq=list(zip(local.route(g.m,g.d),arrays[str(r['seed'])]))
    assert len(seq)==r['gates']
    t=time.perf_counter_ns();psi=local.forward(g,seq);q=(psi**2).sum(axis=1);ms=(time.perf_counter_ns()-t)*1.e-6
    assert abs(truth.assess(q,W)['H']-r['scores']['deep']['H'])<1.e-10
    d={}
    for cap in CAPS:
        start=time.perf_counter_ns();v,info=simulate(seq,g.m,cap)
        elapsed=(time.perf_counter_ns()-start)*1.e-6
        H=np.linalg.norm(np.sqrt(q)-np.sqrt(v))/np.sqrt(2.)
        delta=.5*np.sum(abs(q-v))
        assert delta<info['error_bound']+1.e-9
        if cap is None:
            assert H<1.e-9
            assert info['peak_bond']<=min(4**g.d,2**((g.m+1)//2))
        d[str(cap)]=dict(distance=float(H),tv=float(delta),population=truth.assess(v,W)['H'],ms=elapsed,
                         maxerr=float(max(abs(q-v))),**info)
    sites,_=evolve(seq,g.m,None)
    rng=np.random.default_rng(r['seed']+45)
    for k in range(3):
        word,prob=sample(sites,rng);assert abs(prob-q[word])<1.e-10
    return dict(seed=r['seed'],cohort=r['cohort'],law=r['law'],N=r['N'],d=g.d,bits=g.bits,
                dense_ms=ms,caps=d)
def run():
    rows=analyze.read();out=[]
    with np.load('gates.npz') as arr:
        for name,d,b in truth.CASES:
            g=Grid(d,b);w=truth.continuous_weights(name,g)
            for r in [x for x in rows if x['law']==name]:
                out.append(simulate_one(r,arr,w))
            Path('replay.json').write_text(json.dumps(out,indent=1))
            print('Completed',name,len(out),flush=True)
    report(out)
def report(out):
    print('Max cell error',max(x['caps']['None']['maxerr'] for x in out))
    print('Max exact H vs dense',max(x['caps']['None']['distance'] for x in out))
    for c in ['main','stress']:
        r=[x for x in out if x['cohort']==c]
        print(c,'median forward-only ms dense',np.median([x['dense_ms'] for x in r]))
        print('cap medians: H vs circuit, TV, 90th percentile H, max H, count H<=.01, H<=.05, mean H vs truth, median ms')
        for cap in CAPS:
            sub=[x['caps'][str(cap)] for x in r]
            dist=np.array([x['distance'] for x in sub])
            print(cap,np.median(dist),np.median([x['tv'] for x in sub]),np.quantile(dist,.9),max(dist),sum(dist<=.01),sum(dist<=.05),np.mean([x['population'] for x in sub]),np.median([x['ms'] for x in sub]))
        for name,n,s in analyze.parts(r):
            print(name,n,'exact peak med/max',np.median([x['caps']['None']['peak_bond'] for x in s]),max(x['caps']['None']['peak_bond'] for x in s),
                'median H vs circuit',*[round(np.median([x['caps'][str(k)]['distance'] for x in s]),6) for k in CAPS])
if __name__=='__main__':run()
