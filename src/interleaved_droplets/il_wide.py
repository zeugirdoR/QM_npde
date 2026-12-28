"""Exploratory larger-angle stress test following the operator-rank audit."""
import numpy as np,sys,json,study,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from experiment import average,comp
import il_data as ds, il_test as test, interleaved as il, memory as hm,twopop as tp
def job(row):
    g,X,W,folds=ds.data(row)
    out=[]
    for v in folds:
        C=il.Joint(hm.history(v,il.P))
        p={'one':C.out(.47,-.63,1),'two':C.out(.47,-.63,2)}
        z=C.channels(.47,-.63,g.m)
        p.update(deep=z['net'],even=z['even'],pop=z['pop'])
        out.append(p)
    q={k:np.mean([v[k] for v in out],0) for k in out[0]}
    res={k:float(np.sqrt(max(0.,1.-np.sqrt(tp.normalize(v))@W.mean(0)))) for k,v in q.items()}
    return dict(case=row['case'],n=row['n'],seed=row['seed'],part=row['part'],res=res)
def report(rows):
    for r,z in zip(rows,study.read('il_main.json')+study.read('il_rep.json'),strict=True):
        assert r['seed']==z['seed'];r['res']['fit']=z['res']['net']
    for part in ['main','rep']:
        for stress in [False,True]:
            w=[r for r in rows if r['case'].startswith('sign')==stress and r['part']==part]
            print(part,'HIGHER' if stress else 'ORDINARY',len(w),'m-cycle strong mixer minus other')
            for k in w[0]['res']:print(k,average(w,k),*comp(w,'deep',k))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('il_wide.json'));sys.exit()
    with ProcessPoolExecutor(7) as pool:rows=list(pool.map(job,ds.jobs('main')+ds.jobs('rep'),chunksize=2))
    report(rows)
    if '--save' in sys.argv:Path('il_wide.json').write_text(json.dumps(rows,separators=(',',':')))
    else:
        for r,v in zip(rows,study.read('il_wide.json'),strict=True):
            assert r['seed']==v['seed'] and max(abs(a-v['res'][k]) for k,a in r['res'].items())<2.e-9
