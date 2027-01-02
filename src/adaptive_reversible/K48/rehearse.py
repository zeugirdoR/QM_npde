"""Private working test using only development samples and mock packed IBM outputs."""
import os, tempfile,shutil,sys
from pathlib import Path
from types import SimpleNamespace
from qiskit.primitives.containers import BitArray
import numpy as np
from live import unpack,process
import fit,classic,freezer,score,finish,timedfit,adaptive_magnifier as a
from freezer import sha,save
ROOT=Path.cwd()
rng=np.random.default_rng(56302)
def shots(values):
    w=values.shape[-1]
    z=np.sum(values.astype(np.uint64) << (3*np.arange(w,dtype=np.uint64)),axis=-1,dtype=np.uint64)
    b=np.stack([((z>>(8*i))&255).astype(np.uint8) for i in range((w*3+7)//8-1,-1,-1)],axis=-1)
    return BitArray(b,w*3)
for n in [4,10,14]:
 vals=rng.integers(8,size=(3,125,n))
 reg=shots(vals)
 for i in range(3):
    c=unpack(reg,n,i)
    assert np.array_equal(c,a.split_parallel_counts(reg.get_counts(i),n))
    assert np.array_equal(c,np.stack([np.bincount(row,minlength=8) for row in vals[i].T]))
print('independent packed-bit order tests passed')
def mock(stage,ent,P,U):
    results=[]
    for e in ent:
        q=np.array([rng.choice(8,(125,4),p=P[e['kind']][j]) for j in e['idx']])
        z=np.array([rng.choice(8,(125,10),p=U[j]) for j in e['idx']])
        results.append(SimpleNamespace(data=SimpleNamespace(meas=shots(q),direct=shots(z))))
    out={'entries':ent,'shots':125,'wall_s':1,'prepare_s':0.1,'charge':1,'unpack_s':.01,'fit_s':.5,'decode_s':.25}
    process(stage,results,out)
    return out
with tempfile.TemporaryDirectory(dir=ROOT) as trial:
    os.chdir(trial)
    for fn in ('fit.py','protocol.md','freezer.py','layout.py','classic.py','adaptive_magnifier.py','source_process.py','benchmark.py','timedfit.py','finish.py','live.py','available.py'):
        shutil.copyfile(ROOT/fn,fn)
    S=a.draw_sealed_sources(rng,16,16,16)
    save('sealed.json',{'sources':[dict(edge=a.edge_name(s.edge),alpha=list(s.alpha),theta=s.theta,sign=s.sign) for s in S]})
    save('freeze.json',dict(files={},source_sha256=sha('sealed.json')))
    U=np.array([a.exact_unitary_matrix(s.edge,s.alpha,s.theta) for s in S])
    prob=U[:,:,0]**2
    trial1=mock('pilot',[{'kind':'pilot','idx':list(range(48))}]*6,{'pilot':.96*prob+.04/8},.96*prob+.04/8)
    F=fit.pilot(trial1['counts']['pilot'])
    V=np.array([a.exact_unitary_matrix(a.parse_edge_name(f['edge']),f['alpha'],f['theta']) for f in F])
    P={kind:np.array([.86*a.exact_magnifier_state(u,v,3,kind.startswith('flat'),kind.endswith('-'))**2+.14/8 for u,v in zip(U,V)]) for kind in a.STAGE2_BLOCKS}
    ent=[{'kind':k,'idx':[i for i,f in enumerate(F) if f['edge']==a.edge_name(g)]} for k in a.STAGE2_ORDER for g in a.EDGES]
    trial2=mock('refine',[e for e in ent if e['idx']],P,.96*prob+.04/8)
    A=fit.decode(F,trial2['counts'])
    save('quantum.json',dict(estimates=A,p=[(np.array(q['psi_projected'])**2).tolist() for q in A]))
    save('run.json',dict(fits=F,done=True,total_s=5,jobs=dict(pilot=trial1,refine=trial2),estimate_sha=sha('quantum.json'),commitment=freezer.check()))
    save('ideal.json',dict(commitment=freezer.check(),first={k:timedfit.once(k) for k in ('empirical','bic','bayes')}))
    finish.close()
    scores=score.calc(False)
    assert len(scores['rows'])==48 and scores['scores']['quantum']['H']['mean']<.007
    os.chdir(ROOT)
    print('PASS: synthetic tests only')
