"""Bounded K48 runner. Explicit --execute required. No repeat submissions for saved IDs."""
import time
START=time.time()
import sys,json,os,traceback
from pathlib import Path
import numpy as np
import available,layout,fit
from freezer import utc, save, check, sha, bind
from qiskit_ibm_runtime import SamplerV2
clock=time.perf_counter
def usage(u):return {k:v for k,v in u.items() if isinstance(v,(int,float))}
def unpack(r,n,loc=None):
    # BitArray stores the high byte first and bit 0 in the low bit.
    arr=r.array if loc is None else r.array[loc]
    assert r.num_bits==n*3 and arr.ndim==2
    vals=np.zeros(len(arr),dtype=np.uint64)
    for col in arr.T: vals=(vals<<8)|col
    return np.array([np.bincount(((vals>>(3*j))&7).astype(int),minlength=8) for j in range(n)])
def process(stage,res,rec):
    assert len(res)==len(rec['entries'])
    shots=rec['shots']
    for r in res:
        assert r.data.meas.num_shots==shots
        if stage!='scout':assert r.data.direct.num_shots==shots
    if stage=='scout':
        v=unpack(res[0].data.meas,14)
        assert np.all(v.sum(1)==shots)
        q=v[:,0]/shots
        rec.update(counts=v.tolist(),clean=q.tolist(),rank=np.argsort(-q,kind='stable').tolist(),top4=float(np.mean(np.sort(q)[-4:])))
        return
    C={k:np.zeros((48,4,8),np.int64) for k in (['pilot'] if stage=='pilot' else layout.a.STAGE2_BLOCKS)}
    D=np.zeros((48,10,8),np.int64)
    for e,r in zip(rec['entries'],res,strict=True):
        assert r.data.meas.shape==r.data.direct.shape==(len(e['idx']),)
        for i,j in enumerate(e['idx']):
            C[e['kind']][j]+=unpack(r.data.meas,4,i)
            D[j]+=unpack(r.data.direct,10,i)
    for k,v in C.items(): assert np.all(v.sum(-1)==(750 if k=='pilot' else 125*layout.a.STAGE2_BLOCKS[k]))
    assert np.all(D.sum(-1)==(750 if stage=='pilot' else 2250))
    rec.update(counts={k:v.tolist() for k,v in C.items()},direct=D.tolist())
def main():
    assert sys.argv[1:]==['--execute'] and __debug__
    os.umask(0o077); digest=check()
    file=Path('run.json')
    data=json.loads(file.read_text()) if file.exists() else dict(start=START,utc=utc(),commitment=digest,backend='ibm_kingston',jobs={},runs=[])
    assert data['commitment']==digest and not data.get('done')
    data['runs'].append(dict(utc=utc(),script=sha('live.py')))
    def flush(): save(file,data)
    flush()
    s,be,u=available.connect()
    assert be.status().operational and not u['usage_limit_reached']
    data['runs'][-1].update(connected=time.time(),usage=usage(u))
    flush()
    jobs=data['jobs']
    for stage in ['scout','pilot','refine']:
        rec=jobs.get(stage,{})
        if rec.get('done'): continue
        if rec.get('job'):
            job=s.job(rec['job'])
            assert job.backend().name=='ibm_kingston' and digest in job.tags
            print('Retrieving existing',stage,rec['job'],flush=True)
        else:
            assert not rec.get('attempting'), 'Check IBM via tags before resumption'
            now=s.usage()
            remain=min(int(now['usage_remaining_seconds']),int(60*now['usage_remaining_ru']),64-int(sum(x.get('charge',0) for x in jobs.values())))
            assert not now['usage_limit_reached'] and remain>={'scout':54,'pilot':47,'refine':31}[stage], 'insufficient Open Plan allowance'
            budget=min(remain,{'scout':10,'pilot':21,'refine':46}[stage])
            rec=jobs[stage]=dict(usage_before=usage(now),qpu_cap=budget,begin=time.time())
            tic=clock()
            if stage=='scout':
                lines=layout.choose_disjoint_lines(be,14)
            else:
                lines=[jobs['scout']['lines'][i] for i in jobs['scout']['rank']]
            pubs,entries=layout.make(stage,be,lines,None if stage=='scout' else bind(),data.get('fits'))
            rec.update(prepare_s=clock()-tic,lines=lines,entries=entries,shots=5000 if stage=='scout' else 125)
            sampler=SamplerV2(mode=be)
            sampler.options.environment.job_tags=[digest,'K48-'+stage]
            sampler.options.max_execution_time=budget
            tw=sampler.options.twirling
            tw.enable_gates=tw.enable_measure=True
            tw.num_randomizations=50 if stage=='scout' else 5
            tw.shots_per_randomization=100 if stage=='scout' else 25
            rec.update(attempting=True,submit=time.time())
            flush()
            job=sampler.run(pubs,shots=rec['shots'])
            rec.update(job=job.job_id(),accepted=time.time())
            flush()
            print(stage,'submitted',rec['job'],'PUBs',len(pubs),'QPU cap',budget,flush=True)
        res=job.result()
        rec.update(returned=time.time(),wall_s=time.time()-rec['submit'])
        print(stage,'results received',round(rec['wall_s'],2),'s',flush=True)
        tic=clock()
        process(stage,res,rec)
        rec.update(unpack_s=clock()-tic)
        tic=clock()
        if stage=='pilot':
            data['fits']=fit.pilot(rec['counts']['pilot'])
            rec.update(fit_s=clock()-tic)
        if stage=='refine':
            estimates=fit.decode(data['fits'],rec['counts'])
            probs=np.array([r['psi_projected'] for r in estimates])**2
            probs/=probs.sum(axis=1,keepdims=True)
            assert probs.shape==(48,8) and np.all(np.isfinite(probs))
            data['quantum_end']=time.time()
            rec['decode_s']=clock()-tic
            save('quantum.json',{'estimates':estimates,'p':probs.tolist()})
            data.update(estimate_sha=sha('quantum.json'),total_s=data['quantum_end']-data['start'])
        flush()
        mt=job.metrics();us=mt['usage']
        rec.update(charge=float(us.get('qpu_charge_time_seconds',us.get('quantum_seconds'))),ru=us.get('value'),timestamps=mt['timestamps'],done=True)
        print(stage,'verified',rec['charge'],'charged QPU seconds',('top4 '+str(rec['top4'])) if stage=='scout' else '',flush=True)
        flush()
    data['done']=True
    flush()
    print('K48 complete. End-to-end quantum seconds',data['total_s'],'estimate digest',data['estimate_sha'],flush=True)
    data['usage_after']=usage(s.usage());flush()
if __name__=='__main__':
 try:main()
 except Exception as ex:
    print('Stopped at',type(ex).__name__,[(Path(f.filename).name,f.lineno) for f in traceback.extract_tb(ex.__traceback__)[-10:]],flush=True)
    # Never print network request contents or credentials
    if type(ex).__name__ in ('ValueError','IBMInputValueError','RuntimeJobFailureError','IBMRuntimeError','ValidationError','AssertionError','RuntimeJobMaxTimeoutError'):
        import re
        print(re.sub(r'[A-Za-z0-9_-]{32,}', '[redacted]',str(ex)[:360]),flush=True)
    sys.exit(1)
