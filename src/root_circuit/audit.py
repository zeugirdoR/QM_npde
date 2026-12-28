"""Recheck the hardware interface, the positivity guarantee and fresh 6-D trials."""
import json
from pathlib import Path
from math import sqrt
import numpy as np
from roots import (Grid,fit,emit,simulate,pair_indices,parity_lut,measured_density,commute)
from tasks import draw,quadrature
from baselines import walsh
from feedback import learn,run_backend,SimulatedBatches
from resolution import richer_walsh,integral
from time import perf_counter

def bound_checks():
    rng=np.random.default_rng(1201)
    largest=0.
    for m in [3,5,8,12]:
        sign=parity_lut(m)
        pairs=[pair_indices(m,j) for j in range(m)]
        for case in range(30):
            p=np.full(1<<m,1/sqrt(1<<m))
            R=np.ones(m)
            for _ in range(30):
                t=int(rng.integers(m))
                mask=int(rng.integers(1<<m)) & ~(1<<t)
                tang=rng.uniform(-.80,.80)/R[t]
                theta=np.arctan(tang)
                c,s=np.cos(theta),np.sin(theta)
                i,j=pairs[t]
                x,y=p[i],p[j]
                z=sign[i&mask]
                p[i]=c*x-s*z*y
                p[j]=c*y+s*z*x
                u=abs(tang);v=u*R[t]
                flipped=((mask>>np.arange(m))&1)>0
                new=np.where(flipped,R*(1+v)/(1-v),np.minimum(R*(1-u/R[t])/(1-v),(R-v/R)/(1-v)))
                new[t]=(R[t]+u)/(1-v)
                R=np.maximum(1.,new)
                assert p.min()>0
                for axis,(i,j) in enumerate(pairs):
                    observed=np.maximum(p[i]/p[j],p[j]/p[i]).max()
                    largest=max(largest,observed/R[axis])
                    assert observed<R[axis]*(1+1e-12)
    print('Ratio certificate checked after 3600 random pulses. Largest actual-to-bound ratio',largest)

def check_backend():
    g=Grid(4,3)
    meta=json.loads(Path('feedback_example.json').read_text())
    X=draw('chain',g,meta['N'],np.random.default_rng(meta['seed']))
    rng=np.random.default_rng(meta['seed']+4)
    def emulate(qasm,S):
        p=simulate(qasm)**2
        counts=rng.multinomial(S,p/p.sum())
        return {format(i,'012b'):int(counts[i]) for i in np.flatnonzero(counts)}
    gate,p,schedule=run_backend(g,X,emulate)
    stored=Path('feedback_chain.qasm').read_text()
    assert len(schedule)==meta['training_batches']+1
    assert np.array_equal(p*65536,meta['readout_counts'])
    assert emit(12,gate)==stored
    print('Replayed all',len(schedule),'batches through the gate-level backend, total shots',sum(k[1] for k in schedule))
    print('Feedback amplitude min',simulate(stored).min(),'counts and QASM match',p.sum())
    for data in [{}, {'0'*12:10},{'bad':20}]:
        try:measured_density(data,g,20)
        except ValueError:pass
        else:raise AssertionError('Missing or invalid data accepted')
    p2,gates,_=fit(g,X,check=True)
    assert emit(g.m,gates)==Path('exact_chain.qasm').read_text()
    assert np.max(abs(p2-simulate(emit(g.m,gates))))<1e-12
    print('Exact amplitude min',p2.min(),'and all exact alignment steps checked.')

def confirm():
    # Post hoc denser Walsh tuning is assessed on previously unused datasets.
    rng=np.random.default_rng(110386)
    g=Grid(6,2)
    a=integral(4096)
    rows=[]
    for i in range(32):
        X=draw('joint',g,65536,np.random.default_rng(5800000+23*i))
        seed=4800000+31*i
        scores={}
        for label in rng.permutation(['coarse','fine','state','feedback']):
            start=perf_counter()
            if label=='coarse':p=walsh(g,X)
            elif label=='fine':p=richer_walsh(X)
            elif label=='state':p=fit(g,X)[0]**2
            else:
                sim=SimulatedBatches(np.random.default_rng(seed))
                def backend(g,gates,shots):
                    emit(g.m,gates)
                    return sim(g,gates,shots)
                gates=learn(g,X,backend,65536)
                p=backend(g,gates,65536)
            dt=(perf_counter()-start)*1000
            scores[label]=(sqrt(1-np.sqrt(p)@a),dt)
        rows.append(scores)
    for key in ['coarse','fine','state','feedback']:
        h,ms=np.array([r[key] for r in rows]).T
        delta=h-[r['fine'][0] for r in rows]
        print('Fresh N=65536',key,'mean H, SE, median ms, paired H minus fine and SE',
              h.mean(),h.std(ddof=1)/sqrt(len(h)),np.median(ms),delta.mean(),delta.std(ddof=1)/sqrt(len(h)))
    print('Fresh simultaneous wins for feedback vs fine',sum(r['feedback'][0]<r['fine'][0] and r['feedback'][1]<r['fine'][1] for r in rows))
    Path('fresh.json').write_text(json.dumps(rows,indent=1))

def infinite_feedback():
    g=Grid(4,3)
    a=quadrature('chain',g).mean(0)
    hs=[]
    for i in range(16):
        seed=1165536+20*i
        X=draw('chain',g,65536,np.random.default_rng(seed))
        def exact_batch(g,gates,shots):
            return simulate(emit(g.m,gates))**2
        fitted=learn(g,X,exact_batch,65536)
        p=simulate(emit(g.m,fitted))
        hs.append(sqrt(1-p@a))
    print('Chain, exact probabilities substituted for all feedback batches with the same safety rule. Mean H and SE',np.mean(hs),np.std(hs,ddof=1)/4)
if __name__=='__main__':
    bound_checks()
    check_backend()
    confirm()
    infinite_feedback()
