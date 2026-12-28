"""Independent follow-up with a parameter-free permutation-invariant response calibration."""
import time,json,numpy as np
from pathlib import Path
from roots import Grid
import report,memory,bench,truth
from correction import Calibration
METHODS=('hist','grid','forest','cal_ideal','cal_shots')
def fit(k,g,X,seed,cal):
    if k.startswith('cal_'):return memory.fit(X,g.bits,k[4:],bench.SHOTS,seed+35,calibration=cal)
    return bench.fit(k,g,X,seed)
def run():
    out=[];cache={}
    for j,(law,d,b) in enumerate(truth.CASES[:4]):
        g=Grid(d,b);W=truth.continuous_weights(law,g);pts=bench.cells(g)
        if d not in cache:cache[d]=Calibration(d+2)
        for n in truth.SIZES:
            for i in range(-1,16):
                seed=194000000+j*1000000+n+i*100
                X=truth.data(law,g,n,seed)
                rng=np.random.default_rng(seed+51);q=rng.random((1024,d))
                clocks={k:[] for k in METHODS};models={}
                for it in range(1 if i<0 else 3):
                    for k in rng.permutation(METHODS):
                        start=time.perf_counter_ns()
                        m=fit(k,g,X,seed,cache[d]);v=m.pdf(q)
                        clocks[k].append((time.perf_counter_ns()-start)*1e-6)
                        if k in models:assert np.allclose(v,models[k].pdf(q))
                        models[k]=m
                if i<0:continue
                stats={}
                for k,m in models.items():
                    stats[k]=dict(**truth.assess(m.pdf(pts)/g.M,W),ms=float(np.median(clocks[k])),size=int(m.size))
                    if k.startswith('cal_'):stats[k].update(rules=m.rules,resources=m.resources)
                out.append(dict(seed=seed,law=law,d=d,bits=b,N=n,stats=stats,clocks=clocks))
            Path('confirm.json').write_text(json.dumps(out,indent=1))
            print('completed',law,n,len(out),flush=True)
    summarize(out)
def summarize(out):
    for k in METHODS:print(k,'mean H',report.val(out,k).mean(),'median ms',np.median(report.val(out,k,'ms')))
    for k in ['cal_ideal','cal_shots']:
        for ref in ['grid','forest','hist']:
            b=report.val(out,k)<report.val(out,ref)-1e-10;f=report.val(out,k,'ms')<report.val(out,ref,'ms')
            print(k,ref,'difference and 95% interval',report.interval(out,k,ref),'wins, faster, both',sum(b),sum(f),sum(b&f))
    r=[v['stats']['cal_shots']['resources'] for v in out]
    print('Median shots',np.median([u['shots'] for u in r]),'median CX',np.median([u['updates']*u['K']*(u['K']-1)*bench.SHOTS for u in r]))
    for key,rows in report.groups(out):
        print(*key,*(round(report.val(rows,k).mean(),6) for k in METHODS))
if __name__=='__main__':run()
