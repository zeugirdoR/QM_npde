"""Separate timings of the frozen eight-fold replication estimator and controls."""
import sys,json,time
from pathlib import Path
import numpy as np
import signed as s,s_test as ev,s_wide,study,trials,truth,turns,overlap
KEYS=['net8','matched8','deph8','root8','quad','dual']
def run(k,g,X,Q,cfg):
    if k=='quad' or k=='dual':
        src=turns.source(g,X)
        if k=='quad':
            C=overlap.Cuts(src[2],overlap.split(g.d,g.bits))
            q=overlap.positive(src[2]+.08**2*overlap.diag_phase2(C))
        else:q=turns.Features(g,src).build(1.).shrink(.35,.1)
    else:
        p=cfg['deph' if k=='deph8' else 'root' if k=='root8' else 'net'];x=p[0]
        q=np.zeros(g.M);folds=np.array_split(X,8)
        for i,B in enumerate(folds):
            src=turns.source(g,np.concatenate(folds[:i]+folds[i+1:]))
            f=s.pa.encode(g,src);q0,D=s.geometry(f,x);emp=g.counts(B)/len(B)
            smooth=turns.source(g,B)[2] if p[1]==1 else emp
            J,G=s.scores(q0,D,emp,smooth)
            a=s.rotation(f.n,J,G,len(B),p[1:])[0]
            if k in ('net8','matched8'):a*=.5
            if k=='net8':y=f.from_prob(s.dense(f.n,a,x)[0])
            elif k=='root8':y=s.classical(q0,D,a)
            else:y=f.decode(s_wide.dephgram(f.n,a,x))
            q+=y/8
    return s.model.query(g,q,Q),q
def job(row):
    name=row['case'];_,d,b=next(t for t in trials.CASES if t[0]==name)
    g=s.Grid(d,b);X,W=trials.sample(name,g,row['n'],row['seed'])
    rng=np.random.default_rng(row['seed']+165437);Q=rng.random((1024,d));cfg=ev.policy()
    data={k:[] for k in KEYS}
    for i in range(4):
        for k in rng.permutation(KEYS):
            st=time.perf_counter_ns();v,q=run(k,g,X,Q,cfg);ms=(time.perf_counter_ns()-st)*1.e-6
            if i:data[k].append(ms)
            else:assert abs(np.sqrt(max(0.,1.-np.sqrt(q)@W.mean(0)))-row['res'][k])<1.e-9
    return dict(case=name,n=row['n'],seed=row['seed'],ms=data)
def report(rows):
    for stress in (False,True):
        w=[r for r in rows if r['case'].startswith('sign')==stress]
        print('STRESS' if stress else 'ORDINARY',len(w),'median ms')
        for k in KEYS:print(k,np.median([np.median(r['ms'][k]) for r in w]))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('s_confirm_time.json'));sys.exit()
    rows=[job(r) for r in study.read('s_confirm.json')[::20]]
    report(rows)
    if '--save' in sys.argv:Path('s_confirm_time.json').write_text(json.dumps(rows))
