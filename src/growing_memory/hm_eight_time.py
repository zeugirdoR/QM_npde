"""Eight-fold extension of the paired CPU measurements."""
import hm_time as tm
import time,json,sys
import study,trials,truth,model,signed as sg,hm_test as ev
from pathlib import Path
import numpy as np
KEYS=['net','matched_deph','off','damp','dual','host']
def bench(row):
    g,X,W,_=sg.data(row);cfg=ev.policy();p=cfg['net']
    rng=np.random.default_rng(row['seed']+49917);Q=rng.random((1024,g.d))
    strings=[rng.integers(g.M,size=128) for v in range(8)]
    ms={k:[] for k in KEYS}
    for j in range(4):
        for k in rng.permutation(KEYS):
            tic=time.perf_counter_ns()
            if k=='dual':val,q=tm.run(k,g,X,Q,cfg,None)
            else:
                parts=[]
                for v,bits in zip(sg.split(g,X,folds=8),strings):
                    if k=='host':
                        inputs=tm.rc.program(v,p)
                        law=np.bincount(bits,minlength=g.M)/len(bits)
                    else:law=tm.pred(v,k,cfg)
                    parts.append(law)
                q=np.mean(parts,0);val=model.query(g,q,Q)
            dt=(time.perf_counter_ns()-tic)*1.e-6
            if j:ms[k].append(dt)
            elif k!='host':
                loss=np.sqrt(max(0.,1.-np.sqrt(q)@W.mean(0)))
                assert abs(loss-row['res'][dict(off='matched_off',damp='old_damp').get(k,k)])<1.e-9
    return dict(case=row['case'],n=row['n'],seed=row['seed'],ms=ms)
def report(rows):
    for stress in [False,True]:
        w=[r for r in rows if r['case'].startswith('sign')==stress]
        print('STRESS' if stress else 'ORDINARY',len(w),'strata, eight-fold CPU medians (ms)')
        for k in KEYS:print(k,round(np.median([np.median(v['ms'][k]) for v in w]),5))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('hm_eight_time.json'));sys.exit()
    data=study.read('hm_eight.json')
    rows=[bench(next(r for r in data if r['case']==name and r['n']==n)) for name,d,b in trials.CASES for n in truth.SIZES]
    report(rows)
    if '--save' in sys.argv:Path('hm_eight_time.json').write_text(json.dumps(rows))
