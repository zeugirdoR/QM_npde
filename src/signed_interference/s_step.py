"""Finite-pulse line test, a conservative bound, and a separate eight-fold ablation."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json,sys
import numpy as np
import signed as s,s_test as ev,study,turns,truth,trials
from experiment import average,comp,H
STEPS=[.0625,.125,.25,.5,1.,2.]
def job(row):
    g,X,W,folds=s.data(row);w=W.mean(0);cfg=ev.policy();x=cfg['net'][0]
    laws=[];info=[]
    for unit in folds:
        f=unit.f;n=f.n;q0,D,J,G=unit.geom(x);a=s.rotation(n,J,G,unit.m,cfg['net'][1:])[0]
        A=float(a@G[0]);L=float(abs(a).sum())
        t=min(1.,A/(4*L*L)) if L>0. and A>0 else 0.
        p=s.dense(n,np.outer(STEPS+[t],a),x)
        q=f.batch(p)
        cert=A*t-2*L*L*t*t
        diff=4*(np.sqrt(q)-np.sqrt(q0))@np.sqrt(unit.emp)
        assert diff[-1]>=cert-1.e-12
        laws.append(q)
        info.append(dict(steps=diff.tolist(),safe=t,lower=cert,L=L))
    Q=(laws[0]+laws[1])*.5
    loss=lambda q:float(np.sqrt(max(0,1.-np.sqrt(q)@w)))
    res={str(k):loss(v) for k,v in zip(STEPS+['safe'],Q)}
    assert abs(res['1.0']-row['res']['net'])<1.e-9
    for k in ('null','net','root','deph','matched','quad','dual'):res[k]=row['res'][k]
    return dict(case=row['case'],seed=row['seed'],n=row['n'],res=res,info=info)
def many(row):
    g,X,W,folds=s.data(row,folds=8);w=W.mean(0);cfg=ev.policy();x=cfg['net'][0]
    laws=[]
    for unit in folds:
        f=unit.f;n=f.n
        q0,D,a=unit.params(cfg['net'])
        p=s.dense(n,a,x);pd=s.dense(n,a,x,True)
        laws.append(dict(net=f.from_prob(p[0]),null=q0,matched=f.from_prob(pd[0]),deph=unit.law(cfg['deph'],'deph'),
                         root=unit.law(cfg['root'],'class'),pilot=f.R.sum(0)**2))
    loss=lambda q:float(np.sqrt(max(0,1.-np.sqrt(q)@w)))
    res={k:loss(np.mean([z[k] for z in laws],axis=0)) for k in laws[0]}
    for k in ['net','quad','dual','full']:res['prev_'+k]=row['res'][k]
    return dict(case=row['case'],seed=row['seed'],n=row['n'],res=res)
def report(out):
    rows=out['line']
    for stress in [False,True]:
        w=[r for r in rows if r['case'].startswith('sign')==stress];z=[u for r in w for u in r['info']]
        print('STRESS' if stress else 'ORDINARY',len(w),'safe nonzero median mean max')
        v=[u['safe'] for u in z if u['safe']>0];print(len(v),np.median(v),np.mean(v),max(v))
        print('multiplier, empirical mean I decrease, H mean, paired gap from null')
        for i,k in enumerate(STEPS+['safe']):print(k,np.mean([u['steps'][i] for u in z]),average(w,str(k)),comp(w,str(k),'null'))
        w=[r for r in out['eight'] if r['case'].startswith('sign')==stress];print('8 folds',len(w))
        for k in w[0]['res']:print(k,average(w,k),comp(w,'net',k))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('s_step.json'));sys.exit()
    rows=study.read('s_results.json')
    sub=[r for case in sorted({a['case'] for a in rows}) for m in truth.SIZES for r in [z for z in rows if z['case']==case and z['n']==m][:12]]
    with ProcessPoolExecutor(6) as pool:
        out=dict(line=list(pool.map(job,rows,chunksize=2)),eight=list(pool.map(many,sub,chunksize=2)))
    report(out)
    if '--save' in sys.argv:Path('s_step.json').write_text(json.dumps(out,separators=(',',':')))
    else:
        for k in out:
            for r,v in zip(out[k],study.read('s_step.json')[k],strict=True):
                assert r['seed']==v['seed'] and max(abs(a-v['res'][j]) for j,a in r['res'].items())<2.e-9
