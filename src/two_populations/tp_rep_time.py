"""Independent replication timing. Fit only the pilots needed by each method."""
import tp_time as bench,twopop as tp, signed as s, study, trials, truth, tp_test as ev
import numpy as np,time,json,sys,platform
from pathlib import Path
import turns,model,pairamp as pa
KEYS=['net8','matched8','root8','host8','dual','quad']
def run(k,g,X,Q,cfg,strings):
    if not k.endswith('8'):return bench.run(k,g,X,Q,cfg,None)
    parts=[];folds=np.array_split(X,8)
    for j,block in enumerate(folds):
        train=turns.source(g,np.concatenate(folds[:j]+folds[j+1:]))
        v=s.Split(pa.encode(g,train),g.counts(block)/len(block),None,len(block))
        if k=='host8':
            inputs=tp.program(v,cfg['net']);q=np.bincount(strings[j],minlength=g.M)/len(strings[j])
        elif k=='root8':q=tp.predict(v,cfg['root'],'root')
        else:q=bench.simulate(v,cfg['net'],k=='matched8')
        parts.append(q)
    q=np.mean(parts,0)
    return model.query(g,q,Q),q
def test(row):
    g,X,W,folds=s.data(row,folds=8);cfg=ev.policy()
    rng=np.random.default_rng(row['seed']+95007);Q=rng.random((1024,g.d))
    strings=[rng.choice(g.M,size=128,p=tp.predict(v,cfg['net'])) for v in folds]
    ms={k:[] for k in KEYS}
    for j in range(4):
        for k in rng.permutation(KEYS):
            tic=time.perf_counter_ns();val,q=run(k,g,X,Q,cfg,strings)
            dt=(time.perf_counter_ns()-tic)*1e-6
            if j:ms[k].append(dt)
            else:
                assert np.isfinite(val).all()
                if k!='host8':
                    h=np.sqrt(max(0.,1.-np.sqrt(q)@W.mean(0)))
                    assert abs(h-row['res'][k])<2.e-9,(k,h,row['res'][k])
    return dict(case=row['case'],seed=row['seed'],n=row['n'],ms=ms)
def report(out):
    for stress in (False,True):
        w=[r for r in out if r['case'].startswith('sign')==stress]
        print('STRESS' if stress else 'ORDINARY',len(w),'ms median across strata')
        for k in KEYS:
            print(k,round(np.median([np.median(r['ms'][k]) for r in w]),5))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('tp_rep_time.json'));sys.exit()
    data=study.read('tp_rep.json')
    rows=[test(next(r for r in data if r['case']==name and r['n']==n)) for name,d,b in trials.CASES for n in truth.SIZES]
    report(rows)
    if '--save' in sys.argv:Path('tp_rep_time.json').write_text(json.dumps(rows))
