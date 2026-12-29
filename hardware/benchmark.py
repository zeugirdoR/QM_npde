"""Seven-wire Droplet pilot. Runs locally unless --live-open is explicitly supplied."""
import os
for name in ('QISKIT_NUM_PROCS','RAYON_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import argparse, hashlib, json, sys, platform
from pathlib import Path
from time import perf_counter as now
from datetime import datetime, timezone
from importlib.metadata import version
import numpy as np
from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector
from qiskit.primitives.containers import SamplerPub
from qiskit_aer.primitives import SamplerV2 as AerSampler
from qiskit_ibm_runtime.fake_provider import FakeFez
ROOT = Path(__file__).resolve().parent
ENC = ROOT.parent/'encoding'
sys.path.insert(0,str(ENC))
import hybrid
from tri_gate.build import matching, circuit
from independent import means
tri = hybrid.tri
SHOTS, REPS, DATA_SEED, MASK_SEED, COMPILER_SEED = 64, 6, 260512, 70417, 14
PIN = json.loads((ENC/'demo_modes.json').read_text())
RULE = tri.fitted(256,'coh')
assert (RULE.g,RULE.d,RULE.R,RULE.phase,RULE.lam)==(.12,.74,3,'triple',1.)
BITS = (np.arange(8)[:,None]>>np.arange(3))&1
SIGNS = 1.-2.*((np.arange(128)[:,None]>>np.arange(7))&1)
GRID = tri.Grid(3,1)

def utc():
    return datetime.now(timezone.utc).isoformat()

def save(path,d):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def make_data():
    """Only the scoring code sees the generating masses."""
    rng=np.random.default_rng(DATA_SEED)
    t=np.array([.25,.55,.75])
    laws={'uniform':np.ones(8)/8,
          'product':np.prod(np.where(BITS,t,1-t),axis=1),
          'parity':(1+.65*(-1.)**BITS.sum(1))/8,
          'cluster':np.array([.37,.04,.03,.06,.05,.08,.07,.30])}
    xs=[np.loadtxt(ENC/'demo.csv',delimiter=',')]
    truth=[None]
    names=['archived']
    for k in range(REPS):
        for name,p in laws.items():
            j=rng.choice(8,size=256,p=p)
            xs.append((BITS[j]+rng.random((256,3)))/2.)
            truth.append(p)
            names.append(name)
    return xs,truth,names

def encode(x,pin=False):
    grid,x,r=tri.setup(x,1,'coh')
    src=tri.source(grid,x)
    features=tri.features(src,r.tau)
    f,phase,k=tri.inputs(src,r,features)
    if pin:
        k=np.array([src[3].tolist().index(i) for i in PIN])
        f,phase=features['f'][k],r.lam*features[r.phase][k]
    return f,phase,dict(cells=8,rows=len(x),variables=3,bits=1,
        modes=src[3][k].tolist(),feature_indices=k.tolist(),walsh_root=src[1].tolist(),
        mode_order=src[3].tolist(),agreement=features['f'].tolist(),base=r.base,gain=r.gain)

def decode_z(state,z):
    # This is hybrid.decode following its terminal count-to-Z calculation.
    y=np.array(state['agreement'])
    y[state['feature_indices']]=z
    y*=state['gain']
    lo,hi=-y.max(),1.-y.min()
    for _ in range(64):
        mid=(lo+hi)*.5
        if np.clip(y+mid,0,1).mean()<state['base']:lo=mid
        else:hi=mid
    h=np.ones(8)
    h[state['mode_order']]=np.clip(y+(lo+hi)*.5,0,1)
    q=tri.walsh(h*state['walsh_root'])**2
    return q/q.sum()

def template():
    a=ParameterVector('a',77)
    q=QuantumCircuit(7,7)
    for j in range(7):q.ry(a[j],j)
    for j in range(7):q.rz(a[7+j],j)
    for layer in range(9):
        for j in range(7):q.rz(a[14+layer*7+j],j)
        for i,j in matching(7,layer%3):
            q.rxx(RULE.g,i,j)
            q.ryy(RULE.g,i,j)
            q.rzz(RULE.d,i,j)
    q.measure(range(7),range(7))
    return q,list(a)

def payload(features,masked):
    n=len(features)
    rows=np.array([np.r_[np.arccos(np.clip(f,-1,1)),p] for f,p,_ in features])
    m=SHOTS if masked else 1
    data=np.zeros((n,m,77))
    data[:,:,:14]=rows[:,None,:]
    if masked:
        rng=np.random.default_rng(MASK_SEED)
        data[:,:,14:]=np.pi*rng.integers(2,size=(n,m,63),dtype=np.uint8)
    return data.reshape(-1,77)

def prob(q):
    return Statevector.from_instruction(q.remove_final_measurements(inplace=False)).probabilities()

def compile_for(q,backend):
    isa=transpile(q,backend,optimization_level=3,seed_transpiler=COMPILER_SEED)
    # The last layer leaves wire 3 idle. Its final Rz commutes with Z readout.
    lost=set(q.parameters)-set(isa.parameters)
    if not set(isa.parameters)<=set(q.parameters) or any(p.name!='a[73]' for p in lost):
        raise RuntimeError('Parameter mismatch')
    for gate in isa.data:
        wires=tuple(isa.find_bit(w).index for w in gate.qubits)
        if not backend.target.instruction_supported(operation_name=gate.operation.name,qargs=wires):
            raise ValueError('Unsupported target instruction')
    return isa

def resource(isa):
    return dict(depth=isa.depth(),two_qubit=sum(len(e.qubits)==2 for e in isa.data),
        wires=sorted({isa.find_bit(w).index for e in isa.data for w in e.qubits}),
        readout=[isa.find_bit(e.qubits[0]).index for e in sorted(
            (x for x in isa.data if x.operation.name=='measure'),key=lambda x:isa.find_bit(x.clbits[0]).index)],
        gates=dict(isa.count_ops()))

def ordered(isa,a,values):
    ix=[a.index(p) for p in isa.parameters]
    return np.ascontiguousarray(values[:,ix])

def check_route(isa,q,a,values):
    # Relabel the seven measured physical wires as 0..6 and sum out routing ancillas.
    r=resource(isa)
    wires=r['readout']+sorted(set(r['wires'])-set(r['readout']))
    if len(wires)>16:raise RuntimeError('Too many routing wires for local certification')
    sub=QuantumCircuit(len(wires))
    for gate in isa.data:
        if gate.operation.name!='measure':
            sub.append(gate.operation,[wires.index(isa.find_bit(w).index) for w in gate.qubits])
    worst=0.
    for v in values:
        given=dict(zip(a,v))
        actual=Statevector.from_instruction(sub.assign_parameters({p:given[p] for p in sub.parameters}))
        expected=prob(q.assign_parameters(given))
        worst=max(worst,float(np.max(abs(actual.probabilities(list(range(7)))-expected))))
    if worst>1.e-10:raise RuntimeError('Compiled circuit failed probability check')
    return worst

def preflight(xs):
    q,a=template()
    features=[encode(x,i==0) for i,x in enumerate(xs)]
    clean=payload(features,False)
    noisy=payload(features,True)
    err=0.
    for i,(x,(f,p,state)) in enumerate(zip(xs,features)):
        ref,s=hybrid.make(x,1,PIN if i==0 else None)
        assert state==s
        px=prob(qasm2.loads(ref))
        if i==0:
            assert np.allclose(px,prob(qasm2.load(str(ENC/'seven.qasm'))),atol=1e-12,rtol=0)
        err=max(err,np.max(abs(px-prob(q.assign_parameters(dict(zip(a,clean[i])))))),
                np.max(abs(px@SIGNS-means(f,p))))
        # A different random mask trajectory for each input.
        v=noisy[i*SHOTS+i%SHOTS]
        mask=np.rint(v[14:]/np.pi).astype(int).reshape(9,7)@(1<<np.arange(7))
        refm=circuit(f,p,RULE.g,RULE.d,RULE.R,masks=mask.tolist())
        err=max(err,np.max(abs(prob(qasm2.loads(refm))-prob(q.assign_parameters(dict(zip(a,v)))))))
    assert err<1e-11
    dev=FakeFez()
    isa=compile_for(q,dev)
    for vals,shots in [(clean,SHOTS),(noisy,1)]:
        pub=SamplerPub.coerce((isa,ordered(isa,a,vals)),shots=shots)
        assert pub.shape==(len(vals),) and pub.shots*len(vals)==len(xs)*SHOTS
    return dict(offline_target=dev.name,max_abs_error=float(err),inputs=len(xs),
                params=len(a),compiled_params=isa.num_parameters,
                route_max_error=check_route(isa,q,a,[clean[0],noisy[0],noisy[-1]]),
                matched_shots_per_arm=len(xs)*SHOTS,**resource(isa))

def swap_sampler(xs):
    # Each masked layer eliminates all input coherences in the ensemble.
    # Sample the same noiseless word law by drawing bits and independent swaps.
    rng=np.random.default_rng(421009)
    ft=[encode(x,i==0) for i,x in enumerate(xs)]
    F=np.array([s[0] for s in ft])
    bits=rng.random((len(xs),SHOTS,7))<((1-F[:,None,:])/2.)
    swap=np.sin(RULE.g)**2
    for layer in range(9):
        for i,j in matching(7,layer%3):
            change=(rng.random((len(xs),SHOTS))<swap) & (bits[:,:,i]!=bits[:,:,j])
            bits[:,:,i]^=change
            bits[:,:,j]^=change
    return decode_words(ft,(bits.astype(np.uint8)@(1<<np.arange(7))).astype(np.uint8))

def classical(xs,kind):
    if kind=='sampled_swaps':return swap_sampler(xs)
    out=[]
    for i,x in enumerate(xs):
        if kind=='empirical':
            q=GRID.counts(x)/len(x)
        elif kind=='half_count':
            q=(GRID.counts(x)+.5)/(len(x)+4)
        elif kind=='pilot':
            q=tri.model.pilot(GRID,x)[1]
        elif kind in ('exact_coherent','exact_dephased'):
            f,p,state=encode(x,i==0)
            q=decode_z(state,means(f,p,kind=='exact_dephased'))
        else:raise ValueError(kind)
        out.append(q)
    return np.array(out)

def cpu_runs(xs):
    methods=['empirical','half_count','pilot','exact_dephased','exact_coherent','sampled_swaps']
    raw={k:[] for k in methods}
    for k in methods:classical(xs,k)
    rng=np.random.default_rng(1348)
    results={}
    for _ in range(11):
        for k in rng.permutation(methods).tolist():
            t=now()
            mass=classical(xs,k)
            raw[k].append(now()-t)
            results[k]=dict(masses=mass.tolist(),seconds=dict(total=float(np.median(raw[k]))),
                            batch_seconds_repeats=raw[k])
    return results

def unpack(bitarray,n,masked):
    shape=(n*SHOTS,) if masked else (n,)
    if (bitarray.num_bits!=7 or bitarray.shape!=shape or
        bitarray.num_shots!=(1 if masked else SHOTS)):
        raise RuntimeError('Shot count, bit count or sweep shape mismatch')
    words=bitarray.array.reshape(n,SHOTS).copy()
    if words.max()>=128:raise ValueError('Unexpected register packing')
    return words

def decode_words(features,words):
    # Packed 7-bit shots have wire 0 in the low bit of the one-byte register.
    return np.array([decode_z(rec[2],SIGNS[row].mean(0)) for rec,row in zip(features,words)])

def arm(xs,masked,live=None,ledger=None,cache=None):
    label='dephased' if masked else 'coherent'
    start=utc()
    t0=now()
    features=[encode(x,i==0) for i,x in enumerate(xs)]
    v=payload(features,masked)
    shots=1 if masked else SHOTS
    t1=now()
    q,a=template()
    isa=compile_for(q,live.backend) if live else q
    tc=now()
    if live:
        check_route(isa,q,a,[v[0],v[-1]])
        # Ensure the two independent compilations used the very same routed circuit.
        if cache is not None and 'isa' in cache:
            prev=cache['isa']
            if (prev.num_parameters!=isa.num_parameters or
                prev.assign_parameters(list(isa.parameters))!=isa or resource(isa)!=resource(prev)):
                raise RuntimeError('Routing changed between arms')
        elif cache is not None:cache['isa']=isa
    tv=now()
    vals=ordered(isa,a,v)
    if not live:
        sampler=AerSampler(seed=6911+int(masked),options={'backend_options':{
            'method':'statevector','max_parallel_threads':1}})
    t2=now()
    if live:
        # Exclusive creation prevents accidental resubmission after a connection loss.
        with ledger.open('x') as f:
            json.dump(dict(arm=label,started=start,backend=live.backend.name,state='submitting'),f)
        job=live.submit(isa,vals,shots)
        save(ledger,dict(arm=label,started=start,backend=live.backend.name,job_id=job.job_id()))
        print(label,'submitted',job.job_id(),flush=True)
    else:
        job=sampler.run([(isa,vals)],shots=shots)
    t3=now()
    result=job.result()
    t4=now()
    words=unpack(result[0].data.c,len(xs),masked)
    mass=decode_words(features,words)
    t5=now()
    timings=dict(encoding_and_masks=t1-t0,template_compile_and_bind=(tc-t1)+(t2-tv),route_check=tv-tc,
                 submit=t3-t2,wait_and_download=t4-t3,readout_and_decode=t5-t4,total=t5-t0)
    res=dict(start_utc=start,finish_utc=utc(),masses=mass.tolist(),seconds=timings,
             samples_per_input=SHOTS,bindings=len(vals),shots_per_binding=shots,
             circuit=resource(isa),words=words.tolist(),
             weight_expected=[float(((1-r[0])/2).sum()) for r in features],
             weight_observed=[float(np.mean([int(w).bit_count() for w in row])) for row in words])
    if live:
        res['job_id']=job.job_id()
        save(ledger,res)
        res['ibm']=live.details(job)
        save(ledger,res)
    # Independent count decoder cross-check, outside the fit timer.
    for (_,_,s),row,qout in zip(features,words,mass):
        counts={format(j,'07b'):int(k) for j,k in enumerate(np.bincount(row)) if k}
        if not np.allclose(hybrid.decode(s,counts),qout,atol=1.e-12,rtol=0):
            raise RuntimeError('Counts decoder mismatch')
    return res

def H(x,y):
    return np.linalg.norm(np.sqrt(x)-np.sqrt(y),axis=-1)/np.sqrt(2)

def score(results,truth,names,coh):
    p=np.stack(truth[1:])
    groups=list(dict.fromkeys(names[1:]))
    idx=np.array([np.flatnonzero(np.array(names[1:])==group) for group in groups])
    rng=np.random.default_rng(9194)
    bs=rng.integers(REPS,size=(10000,len(groups),REPS))
    diffs={}
    for key,row in results.items():
        q=np.asarray(row['masses'])
        if q.shape!=(len(truth),8) or np.any(q<0) or not np.allclose(q.sum(1),1):
            raise ValueError('Invalid output density')
        h=H(q[1:],p)
        row['H']=[None]+h.tolist()
        row['mean_H']=float(h.mean())
        row['mean_H_by_law']={k:float(h[j].mean()) for k,j in zip(groups,idx)}
        ref='exact_dephased' if 'dephased' in key else 'exact_coherent'
        if 'words' in row:
            row['archived_H_to_matching_exact_output']=float(H(q[0],results[ref]['masses'][0]))
            row['mean_H_to_matching_exact_output']=float(H(q[1:],results[ref]['masses'][1:]).mean())
    for key,row in results.items():
        if key==coh:continue
        gap=np.array(results[coh]['H'][1:])-np.array(row['H'][1:])
        boot=gap[idx[np.arange(len(idx))[None,:,None],bs]].mean((1,2))
        diffs[key]=dict(mean_H_difference=float(gap.mean()),paired_stratified_bootstrap_95=np.quantile(
            boot,[.025,.975]).tolist(),coherent_wins=int((gap< -1e-12).sum()),
            ties=int((np.abs(gap)<=1e-12).sum()))
    return diffs

def offline(xs,masked):
    # Rerun identical jobs to estimate local latency. One fixed set of shots is scored.
    arm(xs,masked)
    reps=[arm(xs,masked) for _ in range(5)]
    if not all(r['words']==reps[0]['words'] for r in reps):raise RuntimeError('Simulator seed mismatch')
    runs=[r['seconds']['total'] for r in reps]
    out=reps[np.argsort(runs)[2]]
    out['batch_seconds_repeats']=runs
    return out

def profile_ready(profile):
    path=Path.home()/'.qiskit/qiskit-ibm.json'
    if not path.is_file():return False
    from qiskit_ibm_runtime import QiskitRuntimeService
    return profile in QiskitRuntimeService.saved_accounts(filename=str(path))

def run(args):
    xs,truth,names=make_data()
    dest=args.out
    dest.mkdir(exist_ok=True,parents=True)
    live=args.live_open
    if live:
        if not profile_ready(args.profile):raise FileNotFoundError('Named profile missing')
        if any((dest/(name+'.json')).exists() for name in ('coherent','dephased','hardware')):
            raise FileExistsError('Prior job record in this destination')
    report=dict(mode='IBM Open hardware' if live else 'Local ideal Qiskit Aer and CPU only',
        versions={k:version(k) for k in ('numpy','scipy','qiskit','qiskit-aer','qiskit-ibm-runtime')},
        python=platform.python_version(),cpu=platform.machine(),input_seed=DATA_SEED,mask_seed=MASK_SEED,
        shots_per_input=SHOTS,n_per_fit=256,inputs=names,
        true_mass=[None]+[p.tolist() for p in truth[1:]],
        data_sha256=hashlib.sha256(np.array(xs,dtype='<f8').tobytes()).hexdigest(),
        preflight=preflight(xs))
    print('Archive, masks and offline routing verified.',flush=True)
    res=cpu_runs(xs)
    cache={}
    if live:
        from openplan import connect
        t=now()
        engine=connect(args.profile,args.backend)
        report['access_and_backend_discovery_seconds']=now()-t
        report['backend']=engine.backend.name
        print('Selected verified Open Plan device',engine.backend.name,flush=True)
        for masked,label in [(False,'coherent'),(True,'dephased')]:
            res['ibm_'+label]=arm(xs,masked,engine,dest/(label+'.json'),cache)
        coh='ibm_coherent'
    else:
        for masked,label in [(False,'coherent'),(True,'dephased')]:
            res['aer_'+label]=offline(xs,masked)
        coh='aer_coherent'
    report['methods']=res
    report['coherent_minus_other']=score(res,truth,names,coh)
    save(dest/('hardware.json' if live else 'offline.json'),report)
    for k,row in res.items():
        print(f"{k:18s} mean H {row['mean_H']:.7f}    25-fit batch {row['seconds']['total']*1000:.3f} ms")
    print('Paired differences (negative favors coherent):',report['coherent_minus_other'])

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--live-open',action='store_true',help='Submit two actual IBM hardware jobs to a verified Open Plan')
    cli.add_argument('--profile',default='droplet-open')
    cli.add_argument('--backend',default=None)
    cli.add_argument('--out',type=Path,default=Path('results'))
    args=cli.parse_args()
    if not args.live_open:
        run(args)
    else:
        import warnings,logging
        logging.disable(logging.CRITICAL)
        warnings.filterwarnings('ignore',module='qiskit_ibm_runtime.*')
        try:run(args)
        except Exception as ex:
            msgs={FileNotFoundError:'Check the named Qiskit profile and input files.',
                  FileExistsError:'A job record already exists. Check existing jobs before any resubmission.'}
            sys.exit('Live run stopped ('+type(ex).__name__+'). '+msgs.get(type(ex),
                'Check Open Plan access, remaining time, and saved job records. No automatic retry.'))
