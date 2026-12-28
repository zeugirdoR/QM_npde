"""Benchmark on synthetic continuous laws. Output = a normalized probability per cell."""
import json, time, platform
from pathlib import Path
from math import sqrt
import numpy as np
import scipy
from roots import Grid,fit,emit,simulate,commute,incoherent,measured_density
from feedback import learn,SimulatedBatches
from tasks import SUITE,draw,quadrature
import baselines as base

REPS=16
S=65536
SIZES=[4096,65536]

def now():return time.perf_counter_ns()/1e6
def annotate(g,gate,psi,program):
    p=psi**2
    assert np.min(psi)>-1e-12 and abs(p.sum()-1)<1e-10
    changed=gate[::-1]
    rev=simulate(emit(g.m,changed))**2
    mix=incoherent(g.m,gate)
    cut=g.m//2
    sv=np.linalg.svd(psi.reshape(1<<cut,-1),compute_uv=False)
    return dict(pulses=len(gate),cx=program.count('cx '),
                noncommuting=sum(not commute(u,v) for i,u in enumerate(gate) for v in gate[:i]),
                reversed_TV=float(.5*abs(p-rev).sum()),dephased_TV=float(.5*abs(p-mix).sum()),
                entanglement_bits=float(-np.sum(sv**2*np.log2(np.maximum(sv**2,1e-300)))))

def one(law,g,X,quad,seed,example=False):
    def assess(p,ms,**other):
        assert abs(p.sum()-1)<1e-9 and np.min(p)>=0
        h2=1-quad@np.sqrt(p)
        h=sqrt(max(0.,float(h2.mean())))
        return dict(H=h,H2=float(h2.mean()),quad_se=float(np.std(h2,ddof=1)/sqrt(len(h2))/(2*max(1e-12,h))),ms=ms,**other)
    out={}
    # Randomize the order of estimators using a seed distinct from the model and the data.
    order=['histogram','gaussian','walsh','dirichlet','single','exact','feedback']
    np.random.default_rng(seed+9).shuffle(order)
    for method in order:
        start=now()
        if method in ['histogram','gaussian','walsh','dirichlet']:
            p=getattr(base,{'histogram':'hist'}.get(method,method))(g,X)
            out[method]=assess(p,now()-start)
        elif method=='single':
            psi,_,_=fit(g,X,single=True)
            out[method]=assess(psi**2,now()-start)
        elif method=='exact':
            psi,gate,sw=fit(g,X)
            p=psi**2
            cpu=now()-start
            # Replay every elementary gate independently of the fitter.
            prog=emit(g.m,gate)
            physical=simulate(prog)
            q=physical**2
            counts=np.random.default_rng(seed+5).multinomial(S,q/q.sum())
            freq=counts/S
            elapsed=now()-start
            assert counts.sum()==S and max(abs(psi-physical))<1e-11
            out[method]=assess(p,cpu,sweeps=sw,**annotate(g,gate,psi,prog))
            out['exact_readout']=assess(freq,elapsed,shots=S)
            if example:
                Path('exact_chain.qasm').write_text(prog)
                Path('exact_pulses.json').write_text(json.dumps(gate))
        else:
            # Realistic budget: every prefix requires a full batch. The simulator
            # caches the noiseless prefix, then samples the exact multinomial law.
            sm=SimulatedBatches(np.random.default_rng(seed+4))
            tape=[]
            def backend(g,gate,shots):
                text=emit(g.m,gate)
                freq=sm(g,gate,shots)
                tape.append((freq,shots))
                return freq
            gate=learn(g,X,backend,S)
            freq=backend(g,gate,S)
            elapsed=now()-start
            train_shots=sm.shots-S
            # Timing the same controller/code path with already decoded responses,
            # excluding even circuit generation, transmission, and readout.
            it=iter(tape)
            def instant(g,gate,shots):
                batch,n=next(it)
                assert n==shots
                return batch
            s0=now()
            other=learn(g,X,instant,S)
            replay=instant(g,other,S)
            ctrl_ms=now()-s0
            assert other==gate and np.array_equal(freq,replay) and next(it,None) is None
            prog=emit(g.m,gate)
            physical=simulate(prog)
            err=float(max(abs(physical-sm.state)))
            assert err<1e-11
            out['feedback']=assess(freq,elapsed,train_shots=train_shots,total_shots=sm.shots,
                batches=sm.calls,controller_ms=ctrl_ms,amp_error=err,cx_shots=sm.cx_shots,
                **annotate(g,gate,physical,prog))
            out['feedback_ideal']=assess(physical**2,None)
            if example:
                Path('feedback_chain.qasm').write_text(prog)
                Path('feedback_pulses.json').write_text(json.dumps(gate))
                Path('feedback_example.json').write_text(json.dumps(dict(law=law,d=g.d,bits=g.bits,N=len(X),seed=seed,
                    readout_counts=np.rint(freq*S).astype(int).tolist(),training_batches=sm.calls-1,shots_per_batch=S)))
    return out

def summary(trials):
    for law,d,b in SUITE:
        for N in SIZES:
            rows=[r['scores'] for r in trials if r['law']==law and r['N']==N]
            print('\n',law,'d',d,'bits',b,'N',N,'replications',len(rows))
            for key in ['histogram','gaussian','dirichlet','walsh','single','exact','exact_readout','feedback_ideal','feedback']:
                h=np.array([r[key]['H'] for r in rows])
                ms=[r[key]['ms'] for r in rows]
                print('%16s  H %.6f (SE %.6f)   mean H2 %.6f  median ms %s'%(key,h.mean(),h.std(ddof=1)/sqrt(len(h)),
                     np.mean([r[key]['H2'] for r in rows]),'n/a' if ms[0] is None else '%.4f'%np.median(ms)))
            for k in ['feedback','exact']:
                print(k,'median pulses/CX',*[np.median([r[k][v] for r in rows]) for v in ['pulses','cx']],
                      'noncommuting fits',sum(r[k]['noncommuting']>0 for r in rows))
            for k in ['feedback','exact','exact_readout']:
                for base in ['walsh','gaussian']:
                    delta=np.array([r[k]['H']-r[base]['H'] for r in rows])
                    print(k,'minus',base,'paired H delta and SE %.6f %.6f'%(delta.mean(),delta.std(ddof=1)/sqrt(len(delta))),
                          'wins both H and ms:',sum(r[k]['H']<r[base]['H'] and r[k]['ms']<r[base]['ms'] for r in rows))
            print('feedback median controller ms, median total shots, median CX executions',
                  *[np.median([r['feedback'][key] for r in rows]) for key in ('controller_ms','total_shots','cx_shots')])

def main():
    print('Python',platform.python_version(),'NumPy',np.__version__,'SciPy',scipy.__version__)
    allrows=[]
    for idx,(law,d,b) in enumerate(SUITE):
        g=Grid(d,b)
        quad=quadrature(law,g)
        print('Case',law,'oracle continuous grid H',sqrt(max(0,1-np.linalg.norm(quad.mean(0)))),flush=True)
        x=draw(law,g,4096,np.random.default_rng(775))
        one(law,g,x,quad,800)
        for N in SIZES:
            for rep in range(REPS):
                seed=1000000+idx*100000+N+rep*20
                X=draw(law,g,N,np.random.default_rng(seed))
                output=one(law,g,X,quad,seed,example=(law=='chain' and N==65536 and rep==0))
                allrows.append(dict(law=law,d=d,bits=b,N=N,seed=seed,scores=output))
        print('Completed',len(allrows),'training sets',flush=True)
    Path('trials.json').write_text(json.dumps(allrows,indent=1))
    summary(allrows)

if __name__=='__main__':main()
