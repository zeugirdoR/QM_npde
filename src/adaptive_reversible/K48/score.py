"""Evaluate the locked K48 run, with simulated repeats of the classical control only."""
import json,math,sys
from pathlib import Path
import numpy as np
import classic, adaptive_magnifier as a
from freezer import check,bind,sha,save
def load(name):
 return json.loads(Path(name+'.json').read_text())
def normalize(z):
 z=np.abs(np.asarray(z));return z/np.linalg.norm(z,axis=1,keepdims=True)
def angles(v):
 return normalize([a.exact_statevector(a.parse_edge_name(f['edge']),f['alpha'],f['theta']) for f in v])
def stats(x):
 return dict(mean=float(x.mean()),median=float(np.median(x)),rms=float(np.sqrt(np.mean(x**2))),max=float(x.max()))
def quant(x):
 return np.quantile(x,[.025,.975]).tolist()
def calc(repeats=True):
 assert all(sha(k)==v for k,v in load('locked')['sha256'].items())
 d=load('run');iq=load('ideal');q=load('quantum');direct=load('direct')
 assert check()==d['commitment']
 sources=bind()
 true=normalize([a.exact_statevector(s.edge,s.alpha,s.theta) for s in sources])
 assert true.min()>0.1312 and len(sources)==48
 true_e=np.array([a.edge_name(s.edge) for s in sources])
 strata={a.edge_name(e):np.flatnonzero(true_e==a.edge_name(e)) for e in a.EDGES}
 assert all(len(t)==16 for t in strata.values())
 res=np.random.default_rng(2027010249)
 bs=np.hstack([res.choice(j,(20000,len(j)),replace=True) for j in strata.values()])
 fits=d['fits'];ind=[x['individual'] for x in fits];out=q['estimates']
 est={'quantum':normalize(np.sqrt(q['p'])),'raw':normalize([f['psi_nonparam'] for f in out]),'pooled':angles(fits),'individual':angles(ind)}
 est.update({k:normalize(np.sqrt(v['p'])) for k,v in iq['first'].items()})
 if Path('geometric.json').exists():
    assert load('geometric')['method_sha']==sha('extra/method.py')
    est['median']=normalize(np.sqrt(load('geometric')['estimates']))
 est.update({'direct_'+k:normalize(np.sqrt(v['p'])) for k,v in direct['methods'].items()})
 def H(x):return np.linalg.norm(x-true,axis=1)/math.sqrt(2.)
 h={k:H(v) for k,v in est.items()}
 z=h['quantum']
 scores={}
 for k,v in h.items():
    diff=z-v
    scores[k]=dict(H=stats(v),H2=float(np.mean(v*v)),infidelity=float(np.mean(1-(true*est[k]).sum(1)**2)),
      strata={e:float(v[j].mean()) for e,j in strata.items()},mean_q_minus=float(diff.mean()),quantum_reduction=float(1-z.mean()/v.mean()),
      quantum_wins=int(np.sum(diff<0)),q_minus_interval=quant(diff[bs].mean(1)),leave_one_out_range=[float((diff.sum()-diff.max())/47),float((diff.sum()-diff.min())/47)])
 diag={'stage1_correct':int(np.sum(true_e==np.array([f['edge'] for f in fits]))),'final_correct':int(np.sum(true_e==np.array([f['edge_name'] for f in out]))),
       'fallback':sum(f['fallback'] for f in fits),'bound':int(sum(f['vis_individual']<.7000001 or f['vis_individual']>.9999999 for f in fits)),
       'contrast':float(np.mean([e['F_mean'] for e in out])),'pooled_vis':stats(np.array([f['vis'] for f in fits])),
       'pilot_pool_wins':int(sum(h['pooled']<h['individual'])),'pilot_pool_reduction':float(1-h['pooled'].mean()/h['individual'].mean()),
       'pilot_pool_diff_interval':quant((h['pooled']-h['individual'])[bs].mean(1)),
       'primary_bayes_check_224':float(np.max(np.abs(est['bayes']-classic.bayes(iq['first']['bayes']['counts'],order=224))))}
 for k in ['individual','pooled']:
    aa=2*np.arcsin(h[k]/np.sqrt(2))
    diag[k+'_max_angle']=float(max(aa))
    diag[k+'_unsafe']=int((aa>np.arctan(1/np.sqrt(7))/3).sum())
 rows=[dict(index=i+1,edge=true_e[i],**{k:float(x[i]) for k,x in h.items()}) for i in range(48)]
 timing={'elapsed_s':d['total_s'],'job_seconds':sum(r['charge'] for r in d['jobs'].values()),'client_wait_s':sum(r['wall_s'] for r in d['jobs'].values()),'compiler_and_encoding_s':sum(r['prepare_s'] for r in d['jobs'].values()),'data_decode_s':sum(r['unpack_s'] for r in d['jobs'].values()),'fit_s':d['jobs']['pilot']['fit_s'],'output_s':d['jobs']['refine']['decode_s'],'client_residual_s':d['total_s']-sum(r['wall_s'] for r in d['jobs'].values())}
 summary={'scores':scores,'timing':timing,'diagnostics':diag,'rows':rows}
 print(json.dumps({'timing':timing,'diag':diag},indent=2))
 for k,s in scores.items():print(k,s['H']['mean'],s['quantum_wins'],s['q_minus_interval'],s['quantum_reduction'],flush=True)
 if repeats:
    rng=np.random.default_rng(2027010250)
    rep={n:[] for n in iq['first']}
    for batch in range(32):
        samples=np.stack([rng.multinomial(30000,p*p) for _ in range(16) for p in true])
        for k,X in classic.estimate(samples).items():
            v=np.linalg.norm(X.reshape(16,48,8)-true[None,:,:],axis=2)/math.sqrt(2)
            rep[k].append(v)
    mc={}
    for k,arrs in rep.items():
        arr=np.vstack(arrs);assert arr.shape==(512,48)
        m=arr.mean(1)
        mc[k]=dict(mean=float(m.mean()),stddev=float(m.std(ddof=1)),quantum_lower_mean=int(sum(m>z.mean())),reps=len(m),quantile=quant(m),mean_win_count=float((z<arr).sum(1).mean()),paired_interval_vs_mean_comparator=quant((z-arr.mean(0))[bs].mean(1)))
    summary.update(monte_carlo=mc);print(mc)
 return summary
if __name__=='__main__':save('scores.json',calc())
