"""Linear-time exact fully pinched output for the selected zero-angle control."""
import numpy as np,study,op,op_test as test,op_tune as dev,memory as hm,twopop as tp,json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from experiment import average,comp
def law(X):
    x=X.w**2;x[0]=X.a@X.a
    for j in reversed(range(X.m)):
        i=1<<j;l=slice(0,None,i*2);h=slice(i,None,i*2)
        c=X.c[h]**2;s=X.sn[h]**2
        a=x[l];b=x[h];a[:],b[:]=c*a+s*b,s*a+c*b
    return tp.normalize(x)
def job(row):
    g,X,W,folds=dev.folds_for(row,8);w=W.mean(0)
    q=np.mean([law(hm.history(v,op.P)) for v in folds],0)
    score=float(np.sqrt(max(0.,1.-np.sqrt(q)@w)))
    return dict(seed=row['seed'],pinch=score)
def report(data):
    assert test.policy()['pinch']==0.
    main=study.read('op_main.json');rep=study.read('op_rep.json')
    assert len(data)==len(main)+len(rep)
    worst=0.
    for r,v in zip(main+rep,data):
        assert r['seed']==v['seed']
        if 'pinch_opt' in r['res']:worst=max(worst,abs(r['res']['pinch_opt']-v['pinch']))
        r['res']['pinch_opt']=v['pinch']
    print('max error vs full projection at zero',worst);assert worst<1e-10
    for w in (main,rep):
        for stress in (False,True):
            rows=[r for r in w if r['case'].startswith('sign')==stress]
            print(rows[0]['part'],'higher' if stress else 'ordinary',average(rows,'pinch_opt'),*comp(rows,'net','pinch_opt'))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('op_pinch.json'));sys.exit()
    with ProcessPoolExecutor(6) as pool:data=list(pool.map(job,test.jobs('main')+test.jobs('rep')))
    if '--save' in sys.argv:Path('op_pinch.json').write_text(json.dumps(data))
    else:assert max(abs(x['pinch']-y['pinch']) for x,y in zip(data,study.read('op_pinch.json'),strict=True))<1.e-9
    report(data)
