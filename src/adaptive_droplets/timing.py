"""Time the actual QASM export and feed-forward using recorded counts as a zero-delay device.
This excludes the entire time required for a physical processor."""
import numpy as np,json,time
from pathlib import Path
from roots import fwht
import workflow,bench,adaptive as a

def main():
    case=next(v for v in json.loads(Path('demo/records.json').read_text()) if v['name']=='signed_10d_5')
    X,_,_=bench.truth(5,case['seed'])
    rng=np.random.default_rng(case['seed']+178)
    Q=rng.random((1024,10));times=[[],[]];vals=[]
    for rep in range(22):
        for k in rng.permutation(2):
            start=time.perf_counter_ns()
            A=a.signed_summary(X);n=len(X);tau=a.threshold(n,len(A))
            if k==0:
                ids,z=a.direct(fwht(A)/n,tau);model=workflow.Fit(ids,z)
            else:
                nz={int(i):A[i] for i in np.flatnonzero(A)}
                session=workflow.Program(n,nz,10)
                q,T=session.discovery()
                jobs=session.phase_jobs(case['discovery'])
                model=session.decode(case['phases'])
            y=model.pdf(Q)
            end=time.perf_counter_ns()
            assert len(model.ids)==5 and y.shape==(1024,)
            if rep>=2:times[k].append((end-start)*1.e-6)
    for job in (q,jobs[0][0],jobs[1][0]):
        assert 'measure' in job
    vals=[T,jobs[0][1],jobs[1][1]]
    cx=sum(s.count('\ncx ')*r for s,r in [(q,T),*jobs])
    print('median CPU ms for a single frozen five-mode dataset, Walsh and QASM generation with recorded device replies:',np.median(times,axis=1))
    print('T, R, R, total CNOTs',vals,cx)
    Path('timing.json').write_text(json.dumps(dict(seed=case['seed'],cpu_ms=times,shots=vals,cx=cx),indent=1))
if __name__=='__main__':main()
