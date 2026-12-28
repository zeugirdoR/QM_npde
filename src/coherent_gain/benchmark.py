"""Ideal distributions for the score queries, measured CPU times and logical gate counts."""
import platform, time, json
from pathlib import Path
from math import sqrt,pi,sin
import numpy as np
import scipy
import gain, engines, qasm, check
import baselines as base
from tasks import SUITE,draw,quadrature
from roots import Grid
REPS=16
L=1024
SIGNS=65536
READS=65536
SIZES=(4096,65536)
METHODS=['hist','dirichlet','gaussian','walsh','exact','sign','phase']
def now():return time.perf_counter_ns()/1e6

def one(g,X,quad,seed,example=False):
    def evaluate(p,millis,**extra):
        assert np.min(p)>=0 and abs(p.sum()-1)<1.e-10
        v=1-quad@np.sqrt(p);h=sqrt(max(0.,float(v.mean())))
        return dict(H=h,H2=float(v.mean()),ms=millis,quad_se_H=float(v.std(ddof=1)/(2*h*sqrt(len(v)))),**extra)
    result={}
    order=METHODS.copy()
    np.random.default_rng(seed+9).shuffle(order)
    for key in order:
        if key in METHODS[:4]:
            t0=now();p=getattr(base,key)(g,X)
            result[key]=evaluate(p,now()-t0)
            continue
        rng=np.random.default_rng(seed+{'exact':3,'phase':4,'sign':5}[key])
        t0=now()
        e=engines.Engine(key,rng,{'exact':0,'phase':L,'sign':SIGNS}[key])
        pulses=gain.train(g,X,e)
        t1=now()
        psi=engines.state(g.m,pulses)
        p=psi*psi
        t2=now()
        assert psi.min()>=0
        if key!='exact':
            counts=rng.multinomial(READS,p/p.sum())
            empirical=counts/READS
            t3=now()
            assert int(counts.sum())==READS
        program=list(qasm.emit(*qasm.final_circuit(g.m,pulses)))
        q,v=check.simulate(program)
        assert np.max(np.abs(psi-v))<1e-11
        cx=sum(line.startswith('cx ') for line in program)
        noncommuting=sum(not gain.commuting(a,b) for j,a in enumerate(pulses) for b in pulses[:j])
        props=dict(pulses=len(pulses),noncommuting=noncommuting,cx=cx,scalars=e.calls)
        if key=='exact':
            result[key]=evaluate(p,t2-t0,**props)
            continue
        # Replay identical decisions as if the device returned each decoded answer instantly.
        replay=engines.Replay(e.tape)
        rt=now()
        fitted=gain.train(g,X,replay)
        ctrl=now()-rt
        assert fitted==pulses and next(replay.it,None) is None
        phasebits=(L.bit_length()-1) if key=='phase' else 0
        refcost=(2*g.m+1)*(L-1)*e.calls if phasebits else 0
        # Exclude audit, QASM serialization, and the multi-million gate physical emulation.
        result[key]=evaluate(p,t2-t0,fit_ms=t1-t0,controller_ms=ctrl,uses=e.uses,ccx=e.ccx+refcost,
           ccx_loader=e.ccx,qubits=e.width+phasebits,training_executions=e.calls*(1 if phasebits else SIGNS),
           raw_rmse=float(np.mean([(a-b)**2 for a,b in e.tape])**.5),**props)
        result[key+'_read']=evaluate(empirical,t3-t0,final_shots=READS,final_cx_work=READS*cx)
        if example and key=='phase':
            Path('four_d_fit.qasm').write_text('\n'.join(program)+'\n')
            Path('four_d_fit.json').write_text(json.dumps(dict(seed=seed,N=len(X),law='chain',
                pulses=pulses,readout=counts.tolist(),evaluation=result[key],sampled=result[key+'_read']),indent=1))
    return result

def summarize(rows):
    def values(group,k,v='H'):return np.array([r['scores'][k][v] for r in group])
    def med(group,k,v):return float(np.median(values(group,k,v)))
    for law,d,b in SUITE:
        for n in SIZES:
            g=[r for r in rows if r['law']==law and r['N']==n]
            print('\n',law,d,b,n,'repeats',len(g))
            for k in METHODS+['sign_read','phase_read']:
                h=values(g,k)
                print('%11s  H %.7f SE %.7f   H2 %.7f  median CPU ms %.4f'%(k,h.mean(),
                     h.std(ddof=1)/sqrt(len(h)),values(g,k,'H2').mean(),med(g,k,'ms')))
            for k in ('phase','sign'):
                print(k,'medians', {v:med(g,k,v) for v in ['controller_ms','scalars','uses','qubits','ccx','pulses','noncommuting','raw_rmse']})
            for k in ('phase','phase_read','sign','exact'):
                diff=values(g,k)-values(g,'walsh')
                print(k,'minus Walsh, mean H diff, paired SE and wins',round(diff.mean(),7),
                        round(diff.std(ddof=1)/sqrt(len(diff)),7),int(sum(diff<0)))
    print('\nAll trials',len(rows))
    for k in ('phase','phase_read','exact','sign','sign_read'):
        for ref in ('hist','dirichlet','gaussian','walsh','exact'):
            if k==ref:continue
            good=values(rows,k)<values(rows,ref)
            fast=values(rows,k,'ms')<values(rows,ref,'ms')
            print(k,ref,'wins H, wins CPU ms, both',sum(good),sum(fast),sum(good&fast))
    print('Noncommuting phase fits',sum(values(rows,'phase','noncommuting')>0))
    print('Largest quadrature SE',max(values(rows,k,'quad_se_H').max() for k in METHODS+['phase_read','sign_read']))
    print('Controller zero latency vs Walsh, faster',sum(values(rows,'phase','controller_ms')<values(rows,'walsh','ms')))
    print('mean H and median CPU ms across trials')
    for k in METHODS+['sign_read','phase_read']:
        print(k,values(rows,k).mean(),med(rows,k,'ms'))

def run():
    print(platform.python_version(),np.__version__,scipy.__version__,platform.machine())
    rows=[]
    for idx,(law,d,b) in enumerate(SUITE):
        g=Grid(d,b)
        quad=quadrature(law,g)
        print(law,'grid oracle H',sqrt(1.-np.linalg.norm(quad.mean(0))),flush=True)
        one(g,draw(law,g,4096,np.random.default_rng(994)),quad,300)
        for n in SIZES:
            for i in range(REPS):
                seed=9700000+idx*1000000+n+i*99
                X=draw(law,g,n,np.random.default_rng(seed))
                out=one(g,X,quad,seed,example=(law=='chain' and n==65536 and i==0))
                rows.append(dict(law=law,d=d,bits=b,N=n,seed=seed,scores=out))
        print('Completed',len(rows),flush=True)
    Path('trials.json').write_text(json.dumps(rows,indent=1))
    summarize(rows)
if __name__=='__main__':run()
